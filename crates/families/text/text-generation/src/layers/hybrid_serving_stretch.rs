//! Policy-scheduled serving prefill and decode stretch execution over
//! [`HybridLayerForwardModel`]: per-interval prompt submission so
//! `mlx_working_buffers` never stack across 40-64 layers, N-layer decode
//! async submission cadence, non-final output-head vocabulary skipping,
//! `astro_ssd_prompt_cache` boundary checkpoint collection, and DFlash2
//! hidden-state tap capture.

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheState;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use runtime_integration::MlxRuntime;

use super::hybrid_model::{
    HybridLayerForwardModel, checked_chunk_count_and_offset, embed_hybrid_tokens,
    final_hybrid_vocabulary_logits,
};
use crate::decoder_state::{
    AstroSsdPromptCacheBoundaryCheckpoint, AstroSsdPromptCacheBoundaryCheckpointCollector,
    RequestDecoderStateStack,
};
use crate::execution_error::TextExecutionError;

/// Optional target hidden-state tap capture window for DFlash2 prompt/cooldown
/// stretches.
#[derive(Clone, Copy, Debug)]
pub struct HybridTapCaptureSpec<'tap> {
    pub tap_layer_ids: &'tap [i32],
    pub keep_from_token_offset: usize,
}

/// Output of one policy-scheduled prefill or decode stretch.
pub struct HybridServingStretchOutcome {
    pub final_logits: Option<MlxArray>,
    pub boundary_checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
    pub captured_layer_taps: Vec<MlxArray>,
    pub first_tap_position: i32,
}

/// Advances all layers over `token_ids` without computing the output-head
/// vocabulary projection (used on non-final prompt stretches).
pub fn prefill_hybrid_chunk_state_only<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    token_ids: &[u32],
    position_offset: u32,
    decoder_state: &mut RequestDecoderStateStack,
    boundary_plan: Option<(Vec<usize>, usize)>,
    tap_capture: Option<HybridTapCaptureSpec<'_>>,
    attribution: &mut PerformanceAttribution,
) -> Result<HybridServingStretchOutcome, TextExecutionError> {
    let initial_hidden = embed_hybrid_tokens(model, token_ids)?;
    forward_hybrid_serving_stretch(
        model,
        initial_hidden,
        token_ids.len(),
        position_offset,
        decoder_state,
        boundary_plan,
        tap_capture,
        false,
        attribution,
    )
}

/// Runs a pre-embedded prompt or decode stretch with policy-driven layer
/// submission cadence, optional `astro_ssd_prompt_cache` boundary capture,
/// optional DFlash2 tap capture, and optional final-logit skipping.
#[allow(clippy::too_many_arguments)]
pub fn forward_hybrid_serving_stretch<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    mut hidden: MlxArray,
    stretch_token_len: usize,
    position_offset: u32,
    decoder_state: &mut RequestDecoderStateStack,
    boundary_plan: Option<(Vec<usize>, usize)>,
    tap_capture: Option<HybridTapCaptureSpec<'_>>,
    compute_final_logits: bool,
    attribution: &mut PerformanceAttribution,
) -> Result<HybridServingStretchOutcome, TextExecutionError> {
    let (token_count, rope_offset) =
        checked_chunk_count_and_offset(stretch_token_len, position_offset)?;
    let mut collector = match boundary_plan {
        Some((positions, interval)) if !positions.is_empty() => {
            Some(AstroSsdPromptCacheBoundaryCheckpointCollector::new(
                positions,
                model.boundary_tensor_count(),
                interval,
            )?)
        }
        _ => None,
    };
    let mut tap_slots = build_empty_tap_slots(tap_capture);
    let layer_count = model.hybrid_config().layer_count;
    let mut previous_group_hidden: Option<MlxArray> = None;
    let mut group_start_layer = 0_usize;
    for layer_index in 0..layer_count {
        let layer_state = decoder_state
            .layer_mut(layer_index)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
        hidden = model.forward_hybrid_layer(
            &hidden,
            token_count,
            rope_offset,
            layer_index,
            layer_state,
            collector.as_mut(),
            attribution,
        )?;
        record_layer_tap_if_requested(
            model.runtime(),
            &hidden,
            token_count,
            layer_index,
            tap_capture,
            &mut tap_slots,
        )?;
        submit_hybrid_layer_cadence(
            model,
            &hidden,
            token_count,
            layer_index,
            layer_count,
            &mut group_start_layer,
            decoder_state,
            collector.as_ref(),
            &tap_slots,
            &mut previous_group_hidden,
        )?;
    }
    if let Some(prev_hidden) = previous_group_hidden.take() {
        model.runtime().evaluate_arrays(&[&prev_hidden])?;
    }
    finalize_hybrid_serving_stretch(
        model,
        &hidden,
        token_count,
        rope_offset,
        decoder_state,
        collector,
        tap_capture,
        tap_slots,
        compute_final_logits,
    )
}

fn build_empty_tap_slots(tap_capture: Option<HybridTapCaptureSpec<'_>>) -> Vec<Option<MlxArray>> {
    let slot_count = tap_capture.map_or(0, |spec| spec.tap_layer_ids.len());
    let mut slots = Vec::with_capacity(slot_count);
    slots.resize_with(slot_count, || None);
    slots
}

fn record_layer_tap_if_requested(
    runtime: &MlxRuntime,
    hidden: &MlxArray,
    token_count: i32,
    layer_index: usize,
    tap_capture: Option<HybridTapCaptureSpec<'_>>,
    tap_slots: &mut [Option<MlxArray>],
) -> Result<(), TextExecutionError> {
    let Some(spec) = tap_capture else {
        return Ok(());
    };
    let start_row = i32::try_from(spec.keep_from_token_offset).unwrap_or(token_count);
    if start_row >= token_count {
        return Ok(());
    }
    for (slot_index, &tap_layer_id) in spec.tap_layer_ids.iter().enumerate() {
        if tap_layer_id == layer_index as i32 {
            let captured = if start_row > 0 {
                let hidden_width = hidden.shape()[2];
                runtime.slice(
                    hidden,
                    &[0, start_row, 0],
                    &[1, token_count, hidden_width],
                    &[1, 1, 1],
                )?
            } else {
                hidden.retain()?
            };
            tap_slots[slot_index] = Some(captured);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn submit_hybrid_layer_cadence<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    hidden: &MlxArray,
    token_count: i32,
    layer_index: usize,
    layer_count: usize,
    group_start_layer: &mut usize,
    decoder_state: &RequestDecoderStateStack,
    collector: Option<&AstroSsdPromptCacheBoundaryCheckpointCollector>,
    tap_slots: &[Option<MlxArray>],
    previous_group_hidden: &mut Option<MlxArray>,
) -> Result<(), TextExecutionError> {
    let kernels = model.hybrid_kernels();
    let completed_layers = layer_index + 1;
    if token_count <= 1 {
        submit_decode_cadence_if_due(
            model.runtime(),
            hidden,
            completed_layers,
            layer_count,
            kernels.decode_layer_submission_interval,
        )?;
        return Ok(());
    }
    let interval = kernels.prefill_layer_submission_interval;
    if interval == 0
        || (!completed_layers.is_multiple_of(interval) && completed_layers < layer_count)
    {
        return Ok(());
    }
    if let Some(prev_hidden) = previous_group_hidden.take() {
        model.runtime().evaluate_arrays(&[&prev_hidden])?;
    }
    let mut group_roots: Vec<&MlxArray> = vec![hidden];
    append_decoder_state_roots_in_range(
        decoder_state,
        *group_start_layer..completed_layers,
        &mut group_roots,
    );
    if let Some(active_collector) = collector {
        group_roots.extend(active_collector.evaluation_arrays());
    }
    group_roots.extend(tap_slots.iter().filter_map(Option::as_ref));
    model.runtime().async_eval_arrays(&group_roots)?;
    *previous_group_hidden = Some(hidden.retain()?);
    *group_start_layer = completed_layers;
    Ok(())
}

fn submit_decode_cadence_if_due(
    runtime: &MlxRuntime,
    hidden: &MlxArray,
    completed_layers: usize,
    layer_count: usize,
    interval: usize,
) -> Result<(), TextExecutionError> {
    if interval > 0 && completed_layers.is_multiple_of(interval) && completed_layers < layer_count {
        runtime.async_eval_arrays(&[hidden])?;
    }
    Ok(())
}

fn append_decoder_state_roots_in_range<'state>(
    decoder_state: &'state RequestDecoderStateStack,
    layer_range: std::ops::Range<usize>,
    roots: &mut Vec<&'state MlxArray>,
) {
    for visited in layer_range {
        match decoder_state.layer(visited) {
            Some(AstroDecoderStateCacheState::Composite {
                convolution,
                recurrent,
            }) => {
                roots.extend(convolution.state());
                roots.extend(recurrent.state());
            }
            Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) => {
                roots.extend(attention.keys_state());
                roots.extend(attention.values_state());
            }
            None => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_hybrid_serving_stretch<M: HybridLayerForwardModel + ?Sized>(
    model: &M,
    hidden: &MlxArray,
    token_count: i32,
    rope_offset: i32,
    decoder_state: &RequestDecoderStateStack,
    collector: Option<AstroSsdPromptCacheBoundaryCheckpointCollector>,
    tap_capture: Option<HybridTapCaptureSpec<'_>>,
    tap_slots: Vec<Option<MlxArray>>,
    compute_final_logits: bool,
) -> Result<HybridServingStretchOutcome, TextExecutionError> {
    let final_logits = if compute_final_logits {
        Some(final_hybrid_vocabulary_logits(model, hidden, token_count)?)
    } else {
        None
    };
    let captured_layer_taps: Vec<MlxArray> = tap_slots.into_iter().flatten().collect();
    let first_tap_position = tap_capture.map_or(rope_offset, |spec| {
        rope_offset.saturating_add(i32::try_from(spec.keep_from_token_offset).unwrap_or(0))
    });
    if !compute_final_logits || collector.is_some() || !captured_layer_taps.is_empty() {
        let mut sync_roots: Vec<&MlxArray> = vec![hidden];
        append_decoder_state_roots_in_range(
            decoder_state,
            0..decoder_state.layer_count(),
            &mut sync_roots,
        );
        if let Some(ref active_collector) = collector {
            sync_roots.extend(active_collector.evaluation_arrays());
        }
        sync_roots.extend(captured_layer_taps.iter());
        model.runtime().evaluate_arrays(&sync_roots)?;
    }
    let boundary_checkpoints = match collector {
        Some(active_collector) => active_collector.complete()?,
        None => Vec::new(),
    };
    Ok(HybridServingStretchOutcome {
        final_logits,
        boundary_checkpoints,
        captured_layer_taps,
        first_tap_position,
    })
}

/// Collects evaluation roots for `TextModel::async_evaluate_generation` so
/// convolution rolling windows never build a lazy tape across generated tokens.
pub fn collect_hybrid_generation_evaluation_arrays<'state>(
    generated_token: &'state MlxArray,
    decoder_state: &'state RequestDecoderStateStack,
) -> Vec<&'state MlxArray> {
    let mut roots = Vec::with_capacity(1 + decoder_state.layer_count());
    roots.push(generated_token);
    for layer_state in decoder_state.layers() {
        if let AstroDecoderStateCacheState::Composite { convolution, .. } = layer_state
            && let Some(conv_state) = convolution.state()
        {
            roots.push(conv_state);
        }
    }
    decoder_state.append_family_state_evaluation_arrays(&mut roots);
    roots
}
