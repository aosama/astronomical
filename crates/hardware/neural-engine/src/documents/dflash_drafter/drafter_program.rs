//! Multifunction Core ML package builder for a pure-ANE DFlash2 drafter
//! (`drafter.mlmodelc`, issue #3506).
//!
//! Emits two functions sharing one deduplicated `weights/weight.bin` and one
//! set of slot-major per-layer `MLState` KV caches (`drafter_kv_<L>`):
//!
//! - `draft_round_<W>` (default): updates `drafter_kv_<L>` with up to `W` new
//!   target taps, runs all DFlash2 layers over `[anchor | W-1 masks]`, slices
//!   proposal slots `1..W`, applies `final_norm`, and emits `proposal_hidden`
//!   (`H x (W-1)`) plus optional `selector_projected` (`rank x (W-1)`).
//! - `ingest_context_<C>` (e.g. `ingest_context_64`): bulk-ingests `C` prompt
//!   target taps directly into `drafter_kv_<L>` via `fc -> hidden_norm ->
//!   k_proj/k_norm/RoPE + v_proj -> slice_update` with zero attention compute.

use super::drafter_attention::DrafterRoundAttentionInputs;
use super::drafter_layer::{scaled_rms_norm_epsilon, write_dflash_drafter_layer};
use super::drafter_shape::{DFlashDrafterError, DFlashDrafterShape, DrafterWeightEncoding};
use super::drafter_weights::{DFlashDrafterPackageWeights, drafter_linear_conv1x1};
use crate::documents::decoder_layer::root_mean_square_norm::weighted_root_mean_square_norm;
use crate::documents::decoder_layer::stateful_decoder_interface::STATE_SYNC_OUTPUT_NAME;
use crate::documents::mil_graph::{GraphStateHandle, GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::documents::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use crate::documents::package_layout::MlProgramPackageContents;
use crate::graph_interface::{GraphFeature, GraphInt32Input, GraphInterface, GraphState};

pub const DRAFTER_BLOCK_EMBEDDINGS_NAME: &str = "block_embeddings";
pub const DRAFTER_CONTEXT_ROTARY_COSINES_NAME: &str = "context_rotary_cosines";
pub const DRAFTER_CONTEXT_ROTARY_SINES_NAME: &str = "context_rotary_sines";
pub const DRAFTER_BLOCK_ROTARY_COSINES_NAME: &str = "block_rotary_cosines";
pub const DRAFTER_BLOCK_ROTARY_SINES_NAME: &str = "block_rotary_sines";
pub const DRAFTER_CONTEXT_SLOT_START_NAME: &str = "context_slot_start";
pub const DRAFTER_SLIDING_CONTEXT_MASK_NAME: &str = "sliding_context_mask";
pub const DRAFTER_FULL_CONTEXT_MASK_NAME: &str = "full_context_mask";
pub const DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME: &str = "proposal_hidden";
pub const DRAFTER_SELECTOR_PROJECTED_OUTPUT_NAME: &str = "selector_projected";
pub const DRAFTER_INGEST_KV_OUTPUT_PREFIX: &str = "ingested_kv";

const CHANNEL_AXIS: usize = 1;
const TOKEN_AXIS: usize = 3;

/// Function name for one speculative draft round at `block_size`.
#[must_use]
pub fn draft_round_function_name(block_size: usize) -> String {
    format!("draft_round_{block_size}")
}

/// Function name for bulk prompt-tail context ingestion at `ingest_width`.
#[must_use]
pub fn ingest_context_function_name(ingest_width: usize) -> String {
    format!("ingest_context_{ingest_width}")
}

/// Input feature name for tapped target layer `tap_index`.
#[must_use]
pub fn drafter_tap_input_name(tap_index: usize) -> String {
    format!("tap_{tap_index}")
}

/// Output feature name for stateless `ingest_context_<C>` layer `layer_index`
/// slot-major packed KV rows (`[1, ingest_width, 1, 2 * kv_channels]`).
#[must_use]
pub fn drafter_ingest_kv_output_name(layer_index: usize) -> String {
    format!("{DRAFTER_INGEST_KV_OUTPUT_PREFIX}_{layer_index}")
}

/// Persistent slot-major `MLState` KV buffer name for drafter layer `layer_index`.
#[must_use]
pub fn drafter_kv_state_name(layer_index: usize) -> String {
    format!("drafter_kv_{layer_index}")
}

/// Reconstructs the `GraphInterface` for `draft_round_<W>` without reading weights.
pub fn draft_round_interface(
    shape: &DFlashDrafterShape,
) -> Result<GraphInterface, DFlashDrafterError> {
    shape.validate()?;
    let inputs = draft_round_input_features(shape)?;
    let int32_inputs = vec![GraphInt32Input::new(DRAFTER_CONTEXT_SLOT_START_NAME, 1)?];
    let states = drafter_kv_state_descriptors(shape)?;
    let outputs = draft_round_output_features(shape)?;
    Ok(GraphInterface::with_int32_inputs_and_states(
        inputs,
        int32_inputs,
        states,
        outputs,
    )?)
}

fn draft_round_input_features(
    shape: &DFlashDrafterShape,
) -> Result<Vec<GraphFeature>, DFlashDrafterError> {
    let mut inputs = Vec::with_capacity(shape.target_tap_count + 7);
    for tap_index in 0..shape.target_tap_count {
        inputs.push(GraphFeature::new(
            &drafter_tap_input_name(tap_index),
            shape.hidden_size,
            shape.block_size,
        )?);
    }
    for (name, channels) in [
        (DRAFTER_BLOCK_EMBEDDINGS_NAME, shape.hidden_size),
        (
            DRAFTER_CONTEXT_ROTARY_COSINES_NAME,
            shape.rotary_pair_count(),
        ),
        (DRAFTER_CONTEXT_ROTARY_SINES_NAME, shape.rotary_pair_count()),
        (DRAFTER_BLOCK_ROTARY_COSINES_NAME, shape.rotary_pair_count()),
        (DRAFTER_BLOCK_ROTARY_SINES_NAME, shape.rotary_pair_count()),
    ] {
        inputs.push(GraphFeature::new(name, channels, shape.block_size)?);
    }
    if shape.has_sliding_attention_layer() {
        inputs.push(GraphFeature::new(
            DRAFTER_SLIDING_CONTEXT_MASK_NAME,
            shape.kv_slot_count,
            shape.block_size,
        )?);
    }
    if shape.has_full_attention_layer() {
        inputs.push(GraphFeature::new(
            DRAFTER_FULL_CONTEXT_MASK_NAME,
            shape.kv_slot_count,
            1,
        )?);
    }
    Ok(inputs)
}

fn draft_round_output_features(
    shape: &DFlashDrafterShape,
) -> Result<Vec<GraphFeature>, DFlashDrafterError> {
    let mut outputs = vec![GraphFeature::new(
        DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME,
        shape.hidden_size,
        shape.proposal_slot_count(),
    )?];
    if let Some(rank) = shape.selector_rank {
        outputs.push(GraphFeature::new(
            DRAFTER_SELECTOR_PROJECTED_OUTPUT_NAME,
            rank,
            shape.proposal_slot_count(),
        )?);
    }
    outputs.push(GraphFeature::new(STATE_SYNC_OUTPUT_NAME, 1, 1)?);
    Ok(outputs)
}

/// Reconstructs the `GraphInterface` for stateless `ingest_context_<C>`
/// without reading weights.
pub fn ingest_context_interface(
    shape: &DFlashDrafterShape,
) -> Result<GraphInterface, DFlashDrafterError> {
    shape.validate()?;
    let width = shape.ingest_context_width;
    let mut inputs = Vec::with_capacity(shape.target_tap_count + 2);
    for tap_index in 0..shape.target_tap_count {
        inputs.push(GraphFeature::new(
            &drafter_tap_input_name(tap_index),
            shape.hidden_size,
            width,
        )?);
    }
    inputs.push(GraphFeature::new(
        DRAFTER_CONTEXT_ROTARY_COSINES_NAME,
        shape.rotary_pair_count(),
        width,
    )?);
    inputs.push(GraphFeature::new(
        DRAFTER_CONTEXT_ROTARY_SINES_NAME,
        shape.rotary_pair_count(),
        width,
    )?);
    let packed_kv_width = shape.key_value_channels() * 2;
    let mut outputs = Vec::with_capacity(shape.layer_count());
    for layer_index in 0..shape.layer_count() {
        outputs.push(GraphFeature::new(
            &drafter_ingest_kv_output_name(layer_index),
            width,
            packed_kv_width,
        )?);
    }
    Ok(GraphInterface::new(inputs, outputs)?)
}

/// Builds a multifunction Core ML package containing `draft_round_<W>` (default)
/// and `ingest_context_<C>` backed by one deduplicated `weights/weight.bin`.
pub fn build_dflash_drafter_package(
    shape: &DFlashDrafterShape,
    weights: &DFlashDrafterPackageWeights,
    encoding: DrafterWeightEncoding,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), DFlashDrafterError> {
    weights.validate(shape)?;
    let mut program = MilMultiFunctionProgram::new();

    let draft_name = draft_round_function_name(shape.block_size);
    let mut draft_graph = program.start_function();
    write_draft_round_graph(&mut draft_graph, shape, weights, encoding)?;
    program.commit_function(&draft_name, draft_graph)?;

    let ingest_name = ingest_context_function_name(shape.ingest_context_width);
    let mut ingest_graph = program.start_function();
    write_ingest_context_graph(&mut ingest_graph, shape, weights, encoding)?;
    program.commit_function(&ingest_name, ingest_graph)?;

    Ok(program.finish(&draft_name)?)
}

fn write_draft_round_graph(
    graph: &mut MilGraph,
    shape: &DFlashDrafterShape,
    weights: &DFlashDrafterPackageWeights,
    encoding: DrafterWeightEncoding,
) -> Result<(), DFlashDrafterError> {
    let fused_context_rows = fuse_target_taps(graph, shape, weights, shape.block_size, encoding)?;
    let mut block_rows = graph.input(GraphFeature::new(
        DRAFTER_BLOCK_EMBEDDINGS_NAME,
        shape.hidden_size,
        shape.block_size,
    )?);
    let attention_inputs = declare_draft_round_attention_inputs(graph, shape, fused_context_rows)?;
    let kv_states = declare_drafter_kv_states(graph, shape)?;
    let mut state_anchors = Vec::with_capacity(shape.layer_count());
    for (layer_index, (layer_weights, &layer_kind)) in weights
        .layers
        .iter()
        .zip(&shape.layer_attention)
        .enumerate()
    {
        let (next_block, anchor) = write_dflash_drafter_layer(
            graph,
            &block_rows,
            &kv_states[layer_index],
            &attention_inputs,
            layer_weights,
            layer_kind,
            shape,
            encoding,
            layer_index == 0,
        )?;
        block_rows = next_block;
        state_anchors.push(anchor);
    }
    emit_draft_round_outputs(graph, shape, weights, &block_rows, &state_anchors, encoding)
}

fn declare_draft_round_attention_inputs(
    graph: &mut MilGraph,
    shape: &DFlashDrafterShape,
    fused_context_rows: GraphValue,
) -> Result<DrafterRoundAttentionInputs, DFlashDrafterError> {
    let pair_count = shape.rotary_pair_count();
    let block_size = shape.block_size;
    let context_rotary_cosines = graph.input(GraphFeature::new(
        DRAFTER_CONTEXT_ROTARY_COSINES_NAME,
        pair_count,
        block_size,
    )?);
    let context_rotary_sines = graph.input(GraphFeature::new(
        DRAFTER_CONTEXT_ROTARY_SINES_NAME,
        pair_count,
        block_size,
    )?);
    let block_rotary_cosines = graph.input(GraphFeature::new(
        DRAFTER_BLOCK_ROTARY_COSINES_NAME,
        pair_count,
        block_size,
    )?);
    let block_rotary_sines = graph.input(GraphFeature::new(
        DRAFTER_BLOCK_ROTARY_SINES_NAME,
        pair_count,
        block_size,
    )?);
    let sliding_context_mask = if shape.has_sliding_attention_layer() {
        Some(graph.input(GraphFeature::new(
            DRAFTER_SLIDING_CONTEXT_MASK_NAME,
            shape.kv_slot_count,
            block_size,
        )?))
    } else {
        None
    };
    let full_context_mask = if shape.has_full_attention_layer() {
        Some(graph.input(GraphFeature::new(
            DRAFTER_FULL_CONTEXT_MASK_NAME,
            shape.kv_slot_count,
            1,
        )?))
    } else {
        None
    };
    let context_slot_start =
        graph.int32_input(GraphInt32Input::new(DRAFTER_CONTEXT_SLOT_START_NAME, 1)?);
    Ok(DrafterRoundAttentionInputs {
        fused_context_rows,
        context_rotary_cosines,
        context_rotary_sines,
        block_rotary_cosines,
        block_rotary_sines,
        context_slot_start,
        sliding_context_mask,
        full_context_mask,
    })
}

fn emit_draft_round_outputs(
    graph: &mut MilGraph,
    shape: &DFlashDrafterShape,
    weights: &DFlashDrafterPackageWeights,
    block_rows: &GraphValue,
    state_anchors: &[GraphValue],
    encoding: DrafterWeightEncoding,
) -> Result<(), DFlashDrafterError> {
    let proposal_slice =
        graph.slice_axis(block_rows, TOKEN_AXIS, 1, shape.proposal_slot_count())?;
    let final_epsilon = if shape.layer_count() > 0 {
        scaled_rms_norm_epsilon(shape.rms_norm_epsilon)
    } else {
        shape.rms_norm_epsilon
    };
    let proposal_hidden = weighted_root_mean_square_norm(
        graph,
        &proposal_slice,
        CHANNEL_AXIS,
        &weights.final_norm_gain,
        final_epsilon,
    )?;
    graph.output(DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME, &proposal_hidden)?;
    if let Some(selector_proj) = weights.selector_hidden_projection.as_ref() {
        let selector_projected =
            drafter_linear_conv1x1(graph, &proposal_hidden, selector_proj, encoding)?;
        graph.output(DRAFTER_SELECTOR_PROJECTED_OUTPUT_NAME, &selector_projected)?;
    }
    emit_state_sync(graph, state_anchors)
}

fn write_ingest_context_graph(
    graph: &mut MilGraph,
    shape: &DFlashDrafterShape,
    weights: &DFlashDrafterPackageWeights,
    encoding: DrafterWeightEncoding,
) -> Result<(), DFlashDrafterError> {
    let width = shape.ingest_context_width;
    let fused_context_rows = fuse_target_taps(graph, shape, weights, width, encoding)?;
    let context_rotary_cosines = graph.input(GraphFeature::new(
        DRAFTER_CONTEXT_ROTARY_COSINES_NAME,
        shape.rotary_pair_count(),
        width,
    )?);
    let context_rotary_sines = graph.input(GraphFeature::new(
        DRAFTER_CONTEXT_ROTARY_SINES_NAME,
        shape.rotary_pair_count(),
        width,
    )?);

    for (layer_index, layer_weights) in weights.layers.iter().enumerate() {
        let new_kv_rows = super::drafter_attention::project_slot_major_context_kv(
            graph,
            &fused_context_rows,
            &context_rotary_cosines,
            &context_rotary_sines,
            layer_weights,
            shape,
            encoding,
        )?;
        graph.output(&drafter_ingest_kv_output_name(layer_index), &new_kv_rows)?;
    }
    Ok(())
}

/// Fuses per-layer target taps `tap_0 .. tap_{T-1}` by summing per-tap 1x1
/// convolutions (keeping every tensor's channel dimension `<= hidden_size`,
/// safely under ANE's 16,384 axis ceiling even on 4B and 9B) then applying
/// `hidden_norm`.
fn fuse_target_taps(
    graph: &mut MilGraph,
    shape: &DFlashDrafterShape,
    weights: &DFlashDrafterPackageWeights,
    token_width: usize,
    encoding: DrafterWeightEncoding,
) -> Result<GraphValue, DFlashDrafterError> {
    let mut sum: Option<GraphValue> = None;
    for (tap_index, part_weight) in weights.tap_fusion_parts.iter().enumerate() {
        let tap_input = graph.input(GraphFeature::new(
            &drafter_tap_input_name(tap_index),
            shape.hidden_size,
            token_width,
        )?);
        let partial = drafter_linear_conv1x1(graph, &tap_input, part_weight, encoding)?;
        sum = Some(match sum {
            Some(running) => graph.binary(BinaryOperation::Add, &running, &partial)?,
            None => partial,
        });
    }
    let fused = sum.ok_or(DFlashDrafterError::InvalidShape(
        "at least one tap is required",
    ))?;
    Ok(weighted_root_mean_square_norm(
        graph,
        &fused,
        CHANNEL_AXIS,
        &weights.tap_fusion_norm_gain,
        shape.rms_norm_epsilon,
    )?)
}

fn drafter_kv_state_descriptors(
    shape: &DFlashDrafterShape,
) -> Result<Vec<GraphState>, DFlashDrafterError> {
    let packed_kv_width = shape.key_value_channels() * 2;
    let mut states = Vec::with_capacity(shape.layer_count());
    for layer_index in 0..shape.layer_count() {
        states.push(GraphState::new(
            &drafter_kv_state_name(layer_index),
            shape.kv_slot_count,
            packed_kv_width,
        )?);
    }
    Ok(states)
}

fn declare_drafter_kv_states(
    graph: &mut MilGraph,
    shape: &DFlashDrafterShape,
) -> Result<Vec<GraphStateHandle>, DFlashDrafterError> {
    let descriptors = drafter_kv_state_descriptors(shape)?;
    Ok(descriptors
        .into_iter()
        .map(|descriptor| graph.state(descriptor))
        .collect())
}

fn emit_state_sync(
    graph: &mut MilGraph,
    state_anchors: &[GraphValue],
) -> Result<(), DFlashDrafterError> {
    let Some(first) = state_anchors.first() else {
        return Ok(());
    };
    let mut anchor_sum = first.clone();
    for anchor in &state_anchors[1..] {
        anchor_sum = graph.binary(BinaryOperation::Add, &anchor_sum, anchor)?;
    }
    graph.output(STATE_SYNC_OUTPUT_NAME, &anchor_sum)?;
    Ok(())
}
