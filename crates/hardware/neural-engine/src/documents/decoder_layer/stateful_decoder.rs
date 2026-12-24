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
use super::banked_attention::{ArchiveKvBank, BankedAttentionContext, OnlineMergeMode};
use super::causal_attention::{AttentionContext, CONTEXT_MASK_NAME};
use super::deltanet_commit::DeltaNetVerifyFeatureNames;
use super::deltanet_mixer::{DeltaNetMixerState, deltanet_mixer};
use super::feature_names::layer_feature_name;
use super::layer_error::DecoderLayerError;
use super::layer_interface::{
    LAYER_OUTPUTS_NAME, declare_hidden_states, layer_after_mixer, normalized_hidden_states,
};
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape};
use super::residual_scale::ResidualStreamScale;
use super::stacked_decoder::{StackedAttentionLayer, StackedDecoderLayer, StackedDeltaNetLayer};
use super::stateful_decoder_interface::aligned_convolution_state_shape;
pub use super::stateful_decoder_interface::{
    ARCHIVE_BANK_MASK_NAME, ARCHIVE_KEY_VALUE_STATE_PREFIX, ArchiveKvStateSlot,
    CONVOLUTION_STATE_PREFIX, DRAFT_TAPS_OUTPUT_NAME, DecoderLayerKind, KEY_VALUE_STATE_PREFIX,
    MAX_ANE_FUNCTION_STATE_COUNT, RECURRENT_STATE_PREFIX, SLOT_START_NAME, STATE_SYNC_OUTPUT_NAME,
    StatefulChunkInterfaceOptions, archive_kv_bank_location, archive_kv_pair_state_name,
    archive_kv_state_name, archive_kv_state_slots, count_selected_tap_layers,
    stateful_chunk_function_interface, stateful_chunk_function_interface_with_options,
    stateful_chunk_state_count,
};
use crate::documents::mil_graph::{GraphStateHandle, GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::documents::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use crate::documents::package_layout::MlProgramPackageContents;
use crate::graph_interface::{GraphFeature, GraphInt32Input, GraphState};

const CHANNEL_AXIS: usize = 1;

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
    /// Number of read-only full archive KV banks (`kv_archive_<L>_b<k>`) read
    /// by each attention layer in addition to `kv_state_<L>` (the active bank).
    /// Total context capacity is `(1 + archive_bank_count) * context_token_count`.
    pub archive_bank_count: usize,
    /// Total archive bank states declared on the function interface (`>= archive_bank_count`).
    /// Setting this larger than `archive_bank_count` lets a short-context tier
    /// share the same `MLState` schema without reading unused archive banks.
    pub declared_archive_bank_count: usize,
    /// Forces online FlashAttention merge mode even when `archive_bank_count == 0`.
    /// When `archive_bank_count > 0` and this is `None`, defaults to `LogSumExp`.
    pub online_merge_mode: Option<OnlineMergeMode>,
    /// Optional constant residual-stream scale factor `s` in `(0.0, 1.0]`
    /// preventing fp16 matmul saturation in deep stacks (issue #3469).
    pub residual_scale: ResidualStreamScale,
    /// When `true`, DeltaNet layers read `conv_state` / `rec_state` without
    /// mutating them and emit single-chunk WY intermediates for `commit_delta_<W>`.
    pub defer_deltanet_state_commit: bool,
    /// Bitmask of local layer indices whose unscaled post-layer hidden states
    /// are concatenated into the `draft_taps` output (`0` = no taps).
    pub draft_tap_layer_mask: u32,
}

impl Default for StatefulChunkOptions {
    fn default() -> Self {
        Self {
            use_convolution_projections: false,
            publish_recurrence_output_for_multi_token: true,
            use_matmul_hadamard: false,
            archive_bank_count: 0,
            declared_archive_bank_count: 0,
            online_merge_mode: None,
            residual_scale: ResidualStreamScale::IDENTITY,
            defer_deltanet_state_commit: false,
            draft_tap_layer_mask: 0,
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
    archive_bank_mask: Option<GraphValue>,
    slot_start: GraphValue,
}

/// One function width and options to emit inside a multifunction decoder chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkFunctionWithOptions<'name> {
    pub name: &'name str,
    pub token_count: usize,
    pub options: StatefulChunkOptions,
}

/// Builds a multifunction Core ML package where each function can specify its
/// own [`StatefulChunkOptions`] (for example context-tiered `ctx8k` and
/// `ctx64k` functions sharing one deduplicated `weights/weight.bin`).
pub fn stateful_multifunction_chunk_with_options(
    base_layer_shape: DecoderLayerShape,
    function_specs: &[ChunkFunctionWithOptions<'_>],
    default_function_name: &str,
    layers: &[StackedDecoderLayer<'_>],
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), DecoderLayerError> {
    if layers.is_empty() {
        return Err(DecoderLayerError::EmptyDecoderStack);
    }
    let mut multi_program = MilMultiFunctionProgram::new();
    for spec in function_specs {
        let mut graph = multi_program.start_function();
        if spec.options.use_convolution_projections {
            graph.use_convolution_projections();
        }
        if spec.options.use_matmul_hadamard {
            graph.use_matmul_hadamard();
        }
        graph.set_residual_stream_scale(spec.options.residual_scale);
        let function_layer_shape = DecoderLayerShape {
            token_count: spec.token_count,
            ..base_layer_shape
        };
        write_stateful_chunk_graph(&mut graph, function_layer_shape, layers, spec.options)?;
        multi_program.commit_function(spec.name, graph)?;
    }
    Ok(multi_program.finish(default_function_name)?)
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
    let per_function_specs: Vec<ChunkFunctionWithOptions<'_>> = function_specs
        .iter()
        .map(|spec| ChunkFunctionWithOptions {
            name: spec.name,
            token_count: spec.token_count,
            options,
        })
        .collect();
    stateful_multifunction_chunk_with_options(
        base_layer_shape,
        &per_function_specs,
        default_function_name,
        layers,
    )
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
    let shared_attention =
        declare_shared_attention_inputs(graph, layer_shape, layers, options.archive_bank_count)?;
    let mut state_anchors = Vec::with_capacity(layers.len() * 2);
    let mut draft_tap_tensors = Vec::new();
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
                options,
            )?,
        };
        if layer_index < 32 && (options.draft_tap_layer_mask & (1_u32 << layer_index)) != 0 {
            let unscaled_tap = if options.residual_scale.is_identity() {
                hidden_states.clone()
            } else {
                graph.scale(&hidden_states, 1.0 / options.residual_scale.factor())?
            };
            draft_tap_tensors.push(unscaled_tap);
        }
    }
    graph.output(LAYER_OUTPUTS_NAME, &hidden_states)?;
    emit_draft_taps_output(graph, &draft_tap_tensors)?;
    emit_state_sync_output(graph, &state_anchors)?;
    Ok(())
}

fn emit_draft_taps_output(
    graph: &mut MilGraph,
    draft_tap_tensors: &[GraphValue],
) -> Result<(), DecoderLayerError> {
    if draft_tap_tensors.is_empty() {
        return Ok(());
    }
    let joined_taps = if let [single_tap] = draft_tap_tensors {
        single_tap.clone()
    } else {
        let tap_refs: Vec<&GraphValue> = draft_tap_tensors.iter().collect();
        graph.concat(&tap_refs, CHANNEL_AXIS)?
    };
    graph.output(DRAFT_TAPS_OUTPUT_NAME, &joined_taps)?;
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

pub(super) fn commit_state_and_anchor(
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
    archive_bank_count: usize,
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
    let archive_bank_mask = if archive_bank_count > 0 {
        Some(graph.input(GraphFeature::new(
            ARCHIVE_BANK_MASK_NAME,
            archive_bank_count,
            1,
        )?))
    } else {
        None
    };
    let slot_start = graph.int32_input(GraphInt32Input::new(SLOT_START_NAME, 1)?);
    Ok(Some(SharedAttentionInputs {
        rotary_cosines,
        rotary_sines,
        context_mask,
        archive_bank_mask,
        slot_start,
    }))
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
    if options.defer_deltanet_state_commit {
        emit_deferred_deltanet_verify_outputs(
            graph,
            layer_index,
            layer_shape.token_count,
            mixer_outputs.verify_intermediates.as_ref(),
        )?;
    } else {
        commit_deltanet_layer_states(
            graph,
            state_anchors,
            &conv_state,
            &rec_state,
            &mixer_outputs,
            (conv_channels_aligned, conv_width_aligned, heads),
        )?;
    }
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

fn emit_deferred_deltanet_verify_outputs(
    graph: &mut MilGraph,
    layer_index: usize,
    token_count: usize,
    verify_intermediates: Option<
        &crate::documents::decoder_layer::deltanet_mixer::DeltaNetVerifyIntermediates,
    >,
) -> Result<(), DecoderLayerError> {
    let Some(intermediates) = verify_intermediates else {
        return Err(DecoderLayerError::DeferredDeltaNetVerifyUnsupportedWidth { token_count });
    };
    let names = DeltaNetVerifyFeatureNames::for_layer(layer_index);
    graph.output(&names.keys, &intermediates.keys)?;
    graph.output(&names.corrected_values, &intermediates.corrected_values)?;
    graph.output(
        &names.cumulative_log_decays,
        &intermediates.cumulative_log_decays,
    )?;
    graph.output(
        &names.convolution_sequence,
        &intermediates.convolution_sequence,
    )?;
    Ok(())
}

fn commit_deltanet_layer_states(
    graph: &mut MilGraph,
    state_anchors: &mut Vec<GraphValue>,
    conv_state: &GraphStateHandle,
    rec_state: &GraphStateHandle,
    mixer_outputs: &crate::documents::decoder_layer::deltanet_mixer::DeltaNetMixerOutputs,
    dims: (
        usize,
        usize,
        crate::documents::gated_delta_layout::GatedDeltaHeads,
    ),
) -> Result<(), DecoderLayerError> {
    let (conv_channels_aligned, conv_width_aligned, heads) = dims;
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
        conv_state,
        &next_conv_aligned,
    )?);
    state_anchors.push(commit_state_and_anchor(graph, rec_state, &next_rec)?);
    Ok(())
}

pub(crate) fn unpack_slot_major_kv(
    graph: &mut MilGraph,
    packed_kv: &GraphValue,
    slot_count: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<(GraphValue, GraphValue), crate::documents::mil_graph::MilGraphError> {
    let unpacked_kv = graph.reshape(packed_kv, &[slot_count, kv_heads * 2, head_dim])?;
    let head_major_kv = graph.transpose(&unpacked_kv, &[1, 0, 2])?;
    let keys = graph.slice_axis(&head_major_kv, 0, 0, kv_heads)?;
    let values = graph.slice_axis(&head_major_kv, 0, kv_heads, kv_heads)?;
    Ok((keys, values))
}

fn declare_archive_kv_banks(
    graph: &mut MilGraph,
    layer_index: usize,
    mixer_shape: AttentionMixerShape,
    options: StatefulChunkOptions,
) -> Result<Vec<ArchiveKvBank>, DecoderLayerError> {
    let slot_count = mixer_shape.context_token_count;
    let packed_kv_width = mixer_shape.key_value_channels() * 2;
    let kv_heads = mixer_shape.key_value_head_count;
    let head_dim = mixer_shape.head_dimension;
    let declared_archives = options
        .declared_archive_bank_count
        .max(options.archive_bank_count);
    let mut archive_banks = Vec::with_capacity(options.archive_bank_count);
    for state_slot in archive_kv_state_slots(layer_index, declared_archives, slot_count) {
        let archive_state = graph.state(GraphState::new(
            &state_slot.state_name,
            slot_count * state_slot.bank_count,
            packed_kv_width,
        )?);
        if state_slot.first_bank_index >= options.archive_bank_count {
            continue;
        }
        let archive_packed = graph.read_state(&archive_state);
        for sub_index in 0..state_slot.bank_count {
            if state_slot.first_bank_index + sub_index >= options.archive_bank_count {
                break;
            }
            let bank_rows = if state_slot.bank_count == 1 {
                archive_packed.clone()
            } else {
                graph.slice_axis(
                    &archive_packed,
                    CHANNEL_AXIS,
                    sub_index * slot_count,
                    slot_count,
                )?
            };
            let (keys, values) =
                unpack_slot_major_kv(graph, &bank_rows, slot_count, kv_heads, head_dim)?;
            archive_banks.push(ArchiveKvBank { keys, values });
        }
    }
    Ok(archive_banks)
}

fn build_attention_mixer_inputs(
    shared: &SharedAttentionInputs,
    existing_keys: GraphValue,
    existing_values: GraphValue,
    archive_banks: Vec<ArchiveKvBank>,
    options: StatefulChunkOptions,
) -> AttentionMixerInputs {
    let use_banked = options.archive_bank_count > 0 || options.online_merge_mode.is_some();
    if use_banked {
        AttentionMixerInputs {
            rotary_cosines: shared.rotary_cosines.clone(),
            rotary_sines: shared.rotary_sines.clone(),
            context: None,
            banked_context: Some(BankedAttentionContext {
                active_keys: existing_keys,
                active_values: existing_values,
                active_mask: shared.context_mask.clone(),
                archive_banks,
                archive_bank_mask: shared.archive_bank_mask.clone(),
                merge_mode: options
                    .online_merge_mode
                    .unwrap_or(OnlineMergeMode::LogSumExp),
            }),
        }
    } else {
        AttentionMixerInputs {
            rotary_cosines: shared.rotary_cosines.clone(),
            rotary_sines: shared.rotary_sines.clone(),
            context: Some(AttentionContext {
                keys: existing_keys,
                values: existing_values,
                mask: shared.context_mask.clone(),
                keys_and_values_are_slot_major: true,
            }),
            banked_context: None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_stateful_attention_layer(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    state_anchors: &mut Vec<GraphValue>,
    layer_index: usize,
    layer_shape: DecoderLayerShape,
    attention: &StackedAttentionLayer<'_>,
    shared: &SharedAttentionInputs,
    options: StatefulChunkOptions,
) -> Result<GraphValue, DecoderLayerError> {
    let normalized = normalized_hidden_states(
        graph,
        hidden_states,
        attention.weights.input_norm_gain,
        layer_shape.rms_norm_epsilon,
    )?;
    let mixer_shape = attention.mixer_shape;
    let kv_channels = mixer_shape.key_value_channels();
    let slot_count = mixer_shape.context_token_count;
    // Slot-major `[1, bank_slots, 1, 2 * kv_channels]` keeps every token slot
    // on a 64-byte-aligned row so axis-1 `slice_update` updates any slot
    // 0..bank_slots in place on ANE without masked full-buffer rewrites.
    let kv_state = graph.state(GraphState::new(
        &layer_feature_name(KEY_VALUE_STATE_PREFIX, layer_index),
        slot_count,
        kv_channels * 2,
    )?);
    let existing_kv = graph.read_state(&kv_state);
    let (existing_keys, existing_values) = unpack_slot_major_kv(
        graph,
        &existing_kv,
        slot_count,
        mixer_shape.key_value_head_count,
        mixer_shape.head_dimension,
    )?;
    let archive_banks = declare_archive_kv_banks(graph, layer_index, mixer_shape, options)?;
    let mixer_inputs = build_attention_mixer_inputs(
        shared,
        existing_keys,
        existing_values,
        archive_banks,
        options,
    );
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
