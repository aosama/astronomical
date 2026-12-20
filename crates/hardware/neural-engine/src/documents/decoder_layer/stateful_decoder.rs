//! Stacked decoder chunks backed by Core ML `MLState` and multifunction
//! weight sharing (macOS 15+).
//!
//! Each chunk packs several consecutive decoder layers and multiple token
//! widths (for example `prompt_512`, `prompt_64`, and `reply_1`) into a single
//! `.mlpackage` whose functions share one deduplicated `weights/weight.bin`
//! and one `MLState` instance.
//!
//! Three hardware constraints of Core ML's Neural Engine `MLState` backend shape
//! the state layout here:
//! 1. Every `MLState` tensor's last dimension is at least 32 fp16 elements
//!    (64-byte IOSurface row alignment). DeltaNet's `[1, 6144, 1, 3]`
//!    convolution window is stored as `[1, 576, 1, 32]` and reshaped in-graph.
//! 2. Core ML's execution-plan builder requires every `write_state` to be
//!    followed by a live `read_state` connected to a graph output (matching
//!    the `coreml_update_state` decomposition); a 1-element `[1, 1, 1, 1]`
//!    `state_sync` output keeps every trailing `read_state` live without
//!    altering `layer_outputs`.
//! 3. `slice_update` along the last axis enforces the same 64-byte (32-element)
//!    DMA alignment on `slot_start`. Storing attention KV state slot-major as
//!    `[1, context_slots, 1, 2 * kv_channels]` keeps every slot on its own
//!    64-byte-aligned row so axis-1 `slice_update` updates any arbitrary slot
//!    `0..context_slots` in place on ANE.

use super::attention_layer::{ROTARY_COSINES_NAME, ROTARY_SINES_NAME};
use super::attention_mixer::{AttentionMixerInputs, attention_mixer};
use super::causal_attention::{AttentionContext, CONTEXT_MASK_NAME};
use super::deltanet_mixer::{DeltaNetMixerState, deltanet_mixer};
use super::feature_names::layer_feature_name;
use super::layer_error::DecoderLayerError;
use super::layer_interface::{
    LAYER_OUTPUTS_NAME, declare_hidden_states, layer_after_mixer, normalized_hidden_states,
};
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape};
use super::stacked_decoder::{StackedAttentionLayer, StackedDecoderLayer, StackedDeltaNetLayer};
use crate::documents::mil_graph::{GraphStateHandle, GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::documents::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use crate::documents::package_layout::MlProgramPackageContents;
use crate::graph_interface::{GraphFeature, GraphInt32Input, GraphInterface, GraphState};

/// Whether a decoder layer inside a stateful chunk is DeltaNet or Attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderLayerKind {
    DeltaNet,
    Attention,
}

/// Reconstructs the exact [`GraphInterface`] declared by one function of a
/// stateful decoder chunk without needing to rebuild its MIL operations. Used
/// when loading pre-compiled `.mlmodelc` chunks from disk.
pub fn stateful_chunk_function_interface(
    layer_shape: DecoderLayerShape,
    deltanet_shape: DeltaNetMixerShape,
    attention_shape: AttentionMixerShape,
    layer_kinds: &[DecoderLayerKind],
    publish_recurrence_output_for_multi_token: bool,
) -> Result<GraphInterface, DecoderLayerError> {
    if layer_kinds.is_empty() {
        return Err(DecoderLayerError::EmptyDecoderStack);
    }
    let mut inputs = vec![GraphFeature::new(
        super::layer_interface::HIDDEN_STATES_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?];
    let mut int32_inputs = Vec::new();
    if layer_kinds.contains(&DecoderLayerKind::Attention) {
        append_attention_interface_inputs(
            &mut inputs,
            &mut int32_inputs,
            layer_shape.token_count,
            attention_shape,
        )?;
    }
    let (states, mut outputs) = collect_layer_states_and_outputs(
        layer_shape,
        deltanet_shape,
        attention_shape,
        layer_kinds,
        publish_recurrence_output_for_multi_token,
    )?;
    outputs.push(GraphFeature::new(
        LAYER_OUTPUTS_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?);
    outputs.push(GraphFeature::new(STATE_SYNC_OUTPUT_NAME, 1, 1)?);
    Ok(GraphInterface::with_int32_inputs_and_states(
        inputs,
        int32_inputs,
        states,
        outputs,
    )?)
}

fn append_attention_interface_inputs(
    inputs: &mut Vec<GraphFeature>,
    int32_inputs: &mut Vec<GraphInt32Input>,
    token_count: usize,
    attention_shape: AttentionMixerShape,
) -> Result<(), DecoderLayerError> {
    inputs.push(GraphFeature::new(
        ROTARY_COSINES_NAME,
        attention_shape.rotary_pair_count(),
        token_count,
    )?);
    inputs.push(GraphFeature::new(
        ROTARY_SINES_NAME,
        attention_shape.rotary_pair_count(),
        token_count,
    )?);
    inputs.push(GraphFeature::new(
        CONTEXT_MASK_NAME,
        attention_shape.context_token_count,
        1,
    )?);
    int32_inputs.push(GraphInt32Input::new(SLOT_START_NAME, 1)?);
    Ok(())
}

fn collect_layer_states_and_outputs(
    layer_shape: DecoderLayerShape,
    deltanet_shape: DeltaNetMixerShape,
    attention_shape: AttentionMixerShape,
    layer_kinds: &[DecoderLayerKind],
    publish_recurrence_output_for_multi_token: bool,
) -> Result<(Vec<GraphState>, Vec<GraphFeature>), DecoderLayerError> {
    let mut states = Vec::with_capacity(layer_kinds.len() * 2);
    let mut outputs = Vec::with_capacity(layer_kinds.len() + 2);
    let (conv_channels_aligned, conv_width_aligned) =
        aligned_convolution_state_shape(deltanet_shape);
    for (layer_index, kind) in layer_kinds.iter().enumerate() {
        match kind {
            DecoderLayerKind::DeltaNet => {
                states.push(GraphState::new(
                    &layer_feature_name(CONVOLUTION_STATE_PREFIX, layer_index),
                    conv_channels_aligned,
                    conv_width_aligned,
                )?);
                states.push(GraphState::new(
                    &layer_feature_name(RECURRENT_STATE_PREFIX, layer_index),
                    deltanet_shape.heads.value_channels(),
                    deltanet_shape.heads.key_dimension,
                )?);
                if publish_recurrence_output_for_multi_token && layer_shape.token_count > 1 {
                    outputs.push(GraphFeature::new(
                        &layer_feature_name("recurrence_out", layer_index),
                        deltanet_shape.heads.value_channels(),
                        layer_shape.token_count,
                    )?);
                }
            }
            DecoderLayerKind::Attention => {
                // Slot-major `[1, context_slots, 1, 2 * kv_channels]` keeps every
                // slot on its own 64-byte-aligned row so axis-1 `slice_update`
                // updates any arbitrary slot 0..context_slots natively on ANE.
                states.push(GraphState::new(
                    &layer_feature_name(KEY_VALUE_STATE_PREFIX, layer_index),
                    attention_shape.context_token_count,
                    attention_shape.key_value_channels() * 2,
                )?);
            }
        }
    }
    Ok((states, outputs))
}

pub const SLOT_START_NAME: &str = "slot_start";
pub const STATE_SYNC_OUTPUT_NAME: &str = "state_sync";
pub const CONVOLUTION_STATE_PREFIX: &str = "conv_state";
pub const RECURRENT_STATE_PREFIX: &str = "rec_state";
pub const KEY_VALUE_STATE_PREFIX: &str = "kv_state";

const CHANNEL_AXIS: usize = 1;
/// Minimum last-dimension fp16 count for 64-byte ANE IOSurface alignment.
const ALIGNED_STATE_WIDTH: usize = 32;

/// Knobs for building stateful decoder chunks, used to compare projection
/// operators and recurrence placement on real hardware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatefulChunkOptions {
    pub use_convolution_projections: bool,
    /// Multi-token DeltaNet graphs (`token_count > 1`) need the recurrence
    /// output published so Core ML keeps the chunked scan in one ANE partition;
    /// without it, splitting a graph across partitions while `rec_state` is
    /// live fails Core ML plan construction with error `-14`.
    pub publish_recurrence_output_for_multi_token: bool,
    /// Uses the batched `±1` matmul Hadamard rotation at every width, including
    /// `token_count == 1` (`reply_1`), instead of unrolling the 9-stage
    /// Walsh-Hadamard butterfly. Cuts `reply_1` MIL op count roughly in half,
    /// which measured ~8–9 s faster cold `ANECompilerService` specialization
    /// (~11–14% total) at a permanent −18.5% decode penalty (`44.8 -> 36.6
    /// tok/s`), so production bundles keep this `false` (butterfly).
    pub use_matmul_hadamard: bool,
}

impl Default for StatefulChunkOptions {
    fn default() -> Self {
        Self {
            use_convolution_projections: false,
            publish_recurrence_output_for_multi_token: true,
            use_matmul_hadamard: false,
        }
    }
}

/// One function width to emit inside a multifunction decoder chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkFunctionSpec<'name> {
    pub name: &'name str,
    pub token_count: usize,
}

/// Shared position and context inputs declared once for all attention layers
/// inside a stateful chunk.
struct SharedAttentionInputs {
    rotary_cosines: GraphValue,
    rotary_sines: GraphValue,
    context_mask: GraphValue,
    slot_start: GraphValue,
}

/// Builds a multifunction Core ML package for `layers` across every width in
/// `function_specs`, sharing one deduplicated weight blob and identical
/// persistent `MLState` buffers across all functions.
pub fn stateful_multifunction_chunk(
    base_layer_shape: DecoderLayerShape,
    function_specs: &[ChunkFunctionSpec<'_>],
    default_function_name: &str,
    layers: &[StackedDecoderLayer<'_>],
    options: StatefulChunkOptions,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), DecoderLayerError> {
    if layers.is_empty() {
        return Err(DecoderLayerError::EmptyDecoderStack);
    }
    let mut multi_program = MilMultiFunctionProgram::new();
    for spec in function_specs {
        let mut graph = multi_program.start_function();
        if options.use_convolution_projections {
            graph.use_convolution_projections();
        }
        if options.use_matmul_hadamard {
            graph.use_matmul_hadamard();
        }
        let function_layer_shape = DecoderLayerShape {
            token_count: spec.token_count,
            ..base_layer_shape
        };
        write_stateful_chunk_graph(&mut graph, function_layer_shape, layers, options)?;
        multi_program.commit_function(spec.name, graph)?;
    }
    Ok(multi_program.finish(default_function_name)?)
}

/// Builds a single-function stateful graph for `layers` at `layer_shape`.
pub fn stateful_chunk_graph(
    layer_shape: DecoderLayerShape,
    layers: &[StackedDecoderLayer<'_>],
    options: StatefulChunkOptions,
) -> Result<MilGraph, DecoderLayerError> {
    if layers.is_empty() {
        return Err(DecoderLayerError::EmptyDecoderStack);
    }
    let mut graph = MilGraph::new();
    if options.use_convolution_projections {
        graph.use_convolution_projections();
    }
    if options.use_matmul_hadamard {
        graph.use_matmul_hadamard();
    }
    write_stateful_chunk_graph(&mut graph, layer_shape, layers, options)?;
    Ok(graph)
}

fn write_stateful_chunk_graph(
    graph: &mut MilGraph,
    layer_shape: DecoderLayerShape,
    layers: &[StackedDecoderLayer<'_>],
    options: StatefulChunkOptions,
) -> Result<(), DecoderLayerError> {
    let mut hidden_states = declare_hidden_states(graph, layer_shape)?;
    let shared_attention = declare_shared_attention_inputs(graph, layer_shape, layers)?;
    let mut state_anchors = Vec::with_capacity(layers.len() * 2);
    for (layer_index, layer) in layers.iter().enumerate() {
        hidden_states = match layer {
            StackedDecoderLayer::DeltaNet(deltanet) => write_stateful_deltanet_layer(
                graph,
                &hidden_states,
                &mut state_anchors,
                layer_index,
                layer_shape,
                deltanet,
                options,
            )?,
            StackedDecoderLayer::Attention(attention) => write_stateful_attention_layer(
                graph,
                &hidden_states,
                &mut state_anchors,
                layer_index,
                layer_shape,
                attention,
                shared_attention
                    .as_ref()
                    .expect("shared attention inputs exist whenever an attention layer is present"),
            )?,
        };
    }
    graph.output(LAYER_OUTPUTS_NAME, &hidden_states)?;
    emit_state_sync_output(graph, &state_anchors)?;
    Ok(())
}

/// Emits a 1-element `[1, 1, 1, 1]` output summing one element from each
/// updated state's trailing `read_state`. Because it is a graph output,
/// Core ML's optimizer cannot dead-code-eliminate the trailing `read_state`
/// that its ANE execution-plan builder requires, while `layer_outputs` stays
/// bit-for-bit untouched.
fn emit_state_sync_output(
    graph: &mut MilGraph,
    state_anchors: &[GraphValue],
) -> Result<(), DecoderLayerError> {
    let Some(first_anchor) = state_anchors.first() else {
        return Ok(());
    };
    let mut anchor_sum = first_anchor.clone();
    for anchor in &state_anchors[1..] {
        anchor_sum = graph.binary(BinaryOperation::Add, &anchor_sum, anchor)?;
    }
    graph.output(STATE_SYNC_OUTPUT_NAME, &anchor_sum)?;
    Ok(())
}

fn commit_state_and_anchor(
    graph: &mut MilGraph,
    state_handle: &GraphStateHandle,
    new_value: &GraphValue,
) -> Result<GraphValue, DecoderLayerError> {
    graph.write_state(state_handle, new_value)?;
    let refreshed = graph.read_state(state_handle);
    Ok(graph.slice(&refreshed, &[0, 0, 0, 0], &[1, 1, 1, 1])?)
}

fn declare_shared_attention_inputs(
    graph: &mut MilGraph,
    layer_shape: DecoderLayerShape,
    layers: &[StackedDecoderLayer<'_>],
) -> Result<Option<SharedAttentionInputs>, DecoderLayerError> {
    let mut first_attention_shape: Option<AttentionMixerShape> = None;
    for layer in layers {
        if let StackedDecoderLayer::Attention(attention) = layer {
            first_attention_shape = Some(attention.mixer_shape);
            break;
        }
    }
    let Some(mixer_shape) = first_attention_shape else {
        return Ok(None);
    };
    let rotary_cosines = graph.input(GraphFeature::new(
        ROTARY_COSINES_NAME,
        mixer_shape.rotary_pair_count(),
        layer_shape.token_count,
    )?);
    let rotary_sines = graph.input(GraphFeature::new(
        ROTARY_SINES_NAME,
        mixer_shape.rotary_pair_count(),
        layer_shape.token_count,
    )?);
    let context_mask = graph.input(GraphFeature::new(
        CONTEXT_MASK_NAME,
        mixer_shape.context_token_count,
        1,
    )?);
    let slot_start = graph.int32_input(GraphInt32Input::new(SLOT_START_NAME, 1)?);
    Ok(Some(SharedAttentionInputs {
        rotary_cosines,
        rotary_sines,
        context_mask,
        slot_start,
    }))
}

fn aligned_convolution_state_shape(mixer_shape: DeltaNetMixerShape) -> (usize, usize) {
    let element_count = mixer_shape.convolution_channels() * mixer_shape.convolution_window_width();
    if element_count.is_multiple_of(ALIGNED_STATE_WIDTH) {
        (element_count / ALIGNED_STATE_WIDTH, ALIGNED_STATE_WIDTH)
    } else {
        (
            mixer_shape.convolution_channels(),
            mixer_shape.convolution_window_width(),
        )
    }
}

fn effective_deltanet_mixer_shape(
    layer_shape: DecoderLayerShape,
    mixer_shape: DeltaNetMixerShape,
) -> DeltaNetMixerShape {
    if layer_shape.token_count > 1
        && layer_shape.token_count < mixer_shape.recurrence_chunk_token_count
        && layer_shape.token_count.is_power_of_two()
    {
        DeltaNetMixerShape {
            recurrence_chunk_token_count: layer_shape.token_count,
            ..mixer_shape
        }
    } else {
        mixer_shape
    }
}

fn declare_deltanet_states(
    graph: &mut MilGraph,
    layer_index: usize,
    mixer_shape: DeltaNetMixerShape,
) -> Result<(GraphStateHandle, GraphStateHandle, DeltaNetMixerState), DecoderLayerError> {
    let (conv_channels_aligned, conv_width_aligned) = aligned_convolution_state_shape(mixer_shape);
    let heads = mixer_shape.heads;
    let conv_state = graph.state(GraphState::new(
        &layer_feature_name(CONVOLUTION_STATE_PREFIX, layer_index),
        conv_channels_aligned,
        conv_width_aligned,
    )?);
    let rec_state = graph.state(GraphState::new(
        &layer_feature_name(RECURRENT_STATE_PREFIX, layer_index),
        heads.value_channels(),
        heads.key_dimension,
    )?);
    let raw_conv = graph.read_state(&conv_state);
    let conv_window = graph.reshape(
        &raw_conv,
        &[
            1,
            mixer_shape.convolution_channels(),
            1,
            mixer_shape.convolution_window_width(),
        ],
    )?;
    let mixer_state = DeltaNetMixerState {
        convolution_window: conv_window,
        recurrent_state: graph.read_state(&rec_state),
    };
    Ok((conv_state, rec_state, mixer_state))
}

fn write_stateful_deltanet_layer(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    state_anchors: &mut Vec<GraphValue>,
    layer_index: usize,
    layer_shape: DecoderLayerShape,
    deltanet: &StackedDeltaNetLayer<'_>,
    options: StatefulChunkOptions,
) -> Result<GraphValue, DecoderLayerError> {
    let normalized = normalized_hidden_states(
        graph,
        hidden_states,
        deltanet.weights.input_norm_gain,
        layer_shape.rms_norm_epsilon,
    )?;
    let (conv_channels_aligned, conv_width_aligned) =
        aligned_convolution_state_shape(deltanet.mixer_shape);
    let heads = deltanet.mixer_shape.heads;
    let (conv_state, rec_state, mixer_state) =
        declare_deltanet_states(graph, layer_index, deltanet.mixer_shape)?;
    let effective_mixer_shape = effective_deltanet_mixer_shape(layer_shape, deltanet.mixer_shape);
    let mixer_outputs = deltanet_mixer(
        graph,
        &normalized,
        &mixer_state,
        &deltanet.weights.mixer,
        (layer_shape, effective_mixer_shape),
    )?;
    let next_conv_aligned = graph.reshape(
        &mixer_outputs.next_convolution_window,
        &[1, conv_channels_aligned, 1, conv_width_aligned],
    )?;
    let next_rec = graph.reshape(
        &mixer_outputs.final_state,
        &[1, heads.value_channels(), 1, heads.key_dimension],
    )?;
    state_anchors.push(commit_state_and_anchor(
        graph,
        &conv_state,
        &next_conv_aligned,
    )?);
    state_anchors.push(commit_state_and_anchor(graph, &rec_state, &next_rec)?);
    if options.publish_recurrence_output_for_multi_token && layer_shape.token_count > 1 {
        let recurrence_output_name = layer_feature_name("recurrence_out", layer_index);
        graph.output(&recurrence_output_name, &mixer_outputs.recurrence_outputs)?;
    }
    let after_mixer = layer_after_mixer(
        graph,
        hidden_states,
        &mixer_outputs.mixed,
        &deltanet.weights.mlp,
        layer_shape,
    )?;
    Ok(after_mixer.layer_outputs)
}

fn write_stateful_attention_layer(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    state_anchors: &mut Vec<GraphValue>,
    layer_index: usize,
    layer_shape: DecoderLayerShape,
    attention: &StackedAttentionLayer<'_>,
    shared: &SharedAttentionInputs,
) -> Result<GraphValue, DecoderLayerError> {
    let normalized = normalized_hidden_states(
        graph,
        hidden_states,
        attention.weights.input_norm_gain,
        layer_shape.rms_norm_epsilon,
    )?;
    let mixer_shape = attention.mixer_shape;
    let kv_channels = mixer_shape.key_value_channels();
    let kv_heads = mixer_shape.key_value_head_count;
    let head_dim = mixer_shape.head_dimension;
    let slot_count = mixer_shape.context_token_count;
    // Slot-major `[1, context_slots, 1, 2 * kv_channels]` keeps every token
    // slot on a 64-byte-aligned row so axis-1 `slice_update` updates any slot
    // 0..context_slots in place on ANE without masked full-buffer rewrites.
    let kv_state = graph.state(GraphState::new(
        &layer_feature_name(KEY_VALUE_STATE_PREFIX, layer_index),
        slot_count,
        kv_channels * 2,
    )?);
    let existing_kv = graph.read_state(&kv_state);
    let unpacked_kv = graph.reshape(&existing_kv, &[slot_count, kv_heads * 2, head_dim])?;
    let head_major_kv = graph.transpose(&unpacked_kv, &[1, 0, 2])?;
    let existing_keys = graph.slice_axis(&head_major_kv, 0, 0, kv_heads)?;
    let existing_values = graph.slice_axis(&head_major_kv, 0, kv_heads, kv_heads)?;
    let mixer_inputs = AttentionMixerInputs {
        rotary_cosines: shared.rotary_cosines.clone(),
        rotary_sines: shared.rotary_sines.clone(),
        context: Some(AttentionContext {
            keys: existing_keys,
            values: existing_values,
            mask: shared.context_mask.clone(),
            keys_and_values_are_slot_major: true,
        }),
    };
    let mixer_outputs = attention_mixer(
        graph,
        &normalized,
        &mixer_inputs,
        &attention.weights.mixer,
        (layer_shape, mixer_shape),
    )?;
    let new_kv = graph.concat(
        &[&mixer_outputs.new_keys, &mixer_outputs.new_values],
        CHANNEL_AXIS,
    )?;
    let new_kv_rows = if layer_shape.token_count == 1 {
        graph.reshape(&new_kv, &[1, 1, 1, kv_channels * 2])?
    } else {
        graph.transpose(&new_kv, &[0, 3, 2, 1])?
    };
    let updated_kv =
        graph.slice_update_axis(&existing_kv, &new_kv_rows, CHANNEL_AXIS, &shared.slot_start)?;
    state_anchors.push(commit_state_and_anchor(graph, &kv_state, &updated_kv)?);
    let after_mixer = layer_after_mixer(
        graph,
        hidden_states,
        &mixer_outputs.mixed,
        &attention.weights.mlp,
        layer_shape,
    )?;
    Ok(after_mixer.layer_outputs)
}
