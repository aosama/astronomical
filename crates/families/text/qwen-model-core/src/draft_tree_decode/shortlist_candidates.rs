//! Two-tier DFlash2 output-head shortlist scoring: combines a headroom-sized
//! static high-frequency `DraftVocabulary` (~37.5K rows under streamed/tight
//! memory limits up to ~98.5K rows, <40% of a 248K vocabulary, when ample
//! headroom exists) with a per-session dynamic context FIFO ring (up to 1,024
//! unlisted prompt/reply tokens) so DFlash2 avoids scoring the full output
//! head while keeping dynamic identifiers, paths, and domain vocabulary
//! active (issues #3172, #3441).
//!
//! Dynamic logits are padded with `-inf` to `DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY`
//! (1,024) so the concatenated shortlist width is constant (`N_base + 1,024`)
//! across every round: `vocabulary_top_k` never recompiles Metal templates as
//! unlisted tokens arrive, and `mlx_buffer_cache` reuses one fixed buffer shape.

use std::rc::Rc;

use engine_core::speculative_decoding::dflash_drafter::{
    DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY, DynamicContextShortlist, SlotCandidates,
};
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::gpu_token_sampling::{TokenSamplingError, vocabulary_top_k_with_values};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use crate::model::Qwen3_5ModelBase;
use crate::model_math::draft_vocabulary::DraftVocabulary;
use crate::model_math::hadamard_rotation::HadamardRotation;

/// Memoizes the dynamic context ring's gathered output-head rows and fixed-width
/// `[N_base + 1024]` device token-id map across draft rounds, refreshing lazily
/// (no extra blocking evaluation) only when an unlisted token enters the ring
/// or the activation dtype changes.
pub(super) struct DynamicShortlistDeviceMemo {
    memoized_generation: Option<u64>,
    memoized_dtype: Option<MlxDtype>,
    memoized_dynamic_ids: Vec<u32>,
    active_token_ids: Option<MlxArray>,
    dynamic_rows_transposed: Option<MlxArray>,
    dynamic_rows_rotation: Option<Rc<HadamardRotation>>,
    dynamic_row_count: i32,
}

impl DynamicShortlistDeviceMemo {
    pub(super) fn new() -> Self {
        Self {
            memoized_generation: None,
            memoized_dtype: None,
            memoized_dynamic_ids: Vec::new(),
            active_token_ids: None,
            dynamic_rows_transposed: None,
            dynamic_rows_rotation: None,
            dynamic_row_count: 0,
        }
    }

    /// Bytes currently held by the memoized dynamic output-head rows and
    /// active token-id map for `MemoryLedger` request-state accounting.
    #[must_use]
    pub(super) fn payload_byte_count(&self) -> u64 {
        let token_id_bytes = self
            .active_token_ids
            .as_ref()
            .map_or(0, |array| u64::try_from(array.byte_count()).unwrap_or(0));
        let row_bytes = self
            .dynamic_rows_transposed
            .as_ref()
            .map_or(0, |array| u64::try_from(array.byte_count()).unwrap_or(0));
        token_id_bytes.saturating_add(row_bytes)
    }
}

/// Scores `hidden_rows` (`[1, slots, H]`) against `draft_vocabulary` plus any
/// unlisted tokens in `dynamic_shortlist`, extracts the top `candidate_count`
/// `(global_token_id, float32_logit)` pairs per slot on the GPU, and returns
/// `SlotCandidates` ready for `draft_lattice_from_candidates`.
pub(super) fn score_shortlist_candidates(
    model_base: &Qwen3_5ModelBase,
    draft_vocabulary: &DraftVocabulary,
    dynamic_shortlist: Option<&DynamicContextShortlist>,
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo,
    hidden_rows: &MlxArray,
    candidate_count: i32,
) -> Result<SlotCandidates, TextExecutionError> {
    let runtime = model_base.runtime();
    let (shortlist_logits, shortlist_token_ids) = shortlist_logits_and_token_ids(
        model_base,
        draft_vocabulary,
        dynamic_shortlist,
        dynamic_shortlist_memo,
        hidden_rows,
    )?;
    extract_global_top_k_candidates(
        runtime,
        &shortlist_logits,
        shortlist_token_ids,
        candidate_count,
    )
}

fn shortlist_logits_and_token_ids<'memo>(
    model_base: &Qwen3_5ModelBase,
    draft_vocabulary: &'memo DraftVocabulary,
    dynamic_shortlist: Option<&DynamicContextShortlist>,
    dynamic_shortlist_memo: &'memo mut DynamicShortlistDeviceMemo,
    hidden_rows: &MlxArray,
) -> Result<(MlxArray, &'memo MlxArray), TextExecutionError> {
    let runtime = model_base.runtime();
    let static_logits = model_base.quantized_linear(hidden_rows, &draft_vocabulary.output_head)?;
    let Some(shortlist) =
        dynamic_shortlist.filter(|shortlist| !shortlist.dynamic_token_ids().is_empty())
    else {
        return Ok((static_logits, &draft_vocabulary.device_token_ids));
    };
    refresh_dynamic_shortlist_memo_if_dirty(
        model_base,
        draft_vocabulary,
        shortlist,
        dynamic_shortlist_memo,
        hidden_rows.dtype(),
    )?;
    let rotated_dynamic_input;
    let dynamic_hidden_rows = match dynamic_shortlist_memo.dynamic_rows_rotation.as_ref() {
        Some(rotation) => {
            rotated_dynamic_input = model_base.rotate_activations(rotation, hidden_rows)?;
            rotated_dynamic_input.activations()
        }
        None => hidden_rows,
    };
    let combined_logits = combine_static_and_padded_dynamic_logits(
        runtime,
        dynamic_hidden_rows,
        &static_logits,
        dynamic_shortlist_memo.dynamic_rows_transposed.as_ref(),
        dynamic_shortlist_memo.dynamic_row_count,
    )?;
    let shortlist_token_ids = dynamic_shortlist_memo
        .active_token_ids
        .as_ref()
        .unwrap_or(&draft_vocabulary.device_token_ids);
    Ok((combined_logits, shortlist_token_ids))
}

fn extract_global_top_k_candidates(
    runtime: &MlxRuntime,
    shortlist_logits: &MlxArray,
    shortlist_token_ids: &MlxArray,
    candidate_count: i32,
) -> Result<SlotCandidates, TextExecutionError> {
    let slot_count = shortlist_logits.shape()[1];
    let (local_ids, top_k_logits) =
        vocabulary_top_k_with_values(runtime, shortlist_logits, candidate_count)
            .map_err(shortlist_top_k_error)?;
    let flat_local_ids = runtime.reshape(&local_ids, &[slot_count * candidate_count])?;
    let global_ids = runtime.reshape(
        &runtime.take_axis(shortlist_token_ids, &flat_local_ids, 0)?,
        &[slot_count, candidate_count],
    )?;
    let logits = runtime.reshape(&top_k_logits, &[slot_count, candidate_count])?;
    Ok(SlotCandidates {
        token_ids: global_ids,
        logits,
    })
}

fn shortlist_top_k_error(top_k_error: TokenSamplingError) -> TextExecutionError {
    TextExecutionError::Runtime(MlxRuntimeError::RuntimeOperation {
        operation: "shortlist vocabulary top-k",
        description: top_k_error.to_string(),
    })
}

/// Transposed `[hidden, count]` dynamic output-head columns and optional Hadamard rotation.
struct TransposedDynamicRows {
    rows_transposed: MlxArray,
    rotation: Option<Rc<HadamardRotation>>,
}

/// Incremental mutation plan from `memoized_dynamic_ids` to `active_dynamic_ids`.
#[derive(Debug, Eq, PartialEq)]
struct DynamicRingDelta<'active> {
    /// Contiguous overwritten spans `(start_slot, replacement_ids)` inside
    /// `0..memoized_dynamic_ids.len()`.
    overwritten_spans: Vec<(usize, &'active [u32])>,
    /// Newly appended suffix `&active_dynamic_ids[memoized_dynamic_ids.len()..]`.
    appended_suffix: &'active [u32],
}

fn refresh_dynamic_shortlist_memo_if_dirty(
    model_base: &Qwen3_5ModelBase,
    draft_vocabulary: &DraftVocabulary,
    shortlist: &DynamicContextShortlist,
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo,
    activation_dtype: MlxDtype,
) -> Result<(), TextExecutionError> {
    let generation = shortlist.generation();
    if dynamic_shortlist_memo.memoized_generation == Some(generation)
        && dynamic_shortlist_memo.memoized_dtype == Some(activation_dtype)
    {
        return Ok(());
    }
    let runtime = model_base.runtime();
    let dynamic_ids = shortlist.dynamic_token_ids();
    let active_dynamic_ids =
        &dynamic_ids[..dynamic_ids.len().min(DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY)];
    let ring_delta = plan_dynamic_ring_delta(
        &dynamic_shortlist_memo.memoized_dynamic_ids,
        active_dynamic_ids,
        dynamic_shortlist_memo.memoized_dtype,
        activation_dtype,
        dynamic_shortlist_memo.dynamic_rows_transposed.is_some(),
    );
    let Some(transposed_dynamic) = apply_or_rebuild_dynamic_rows(
        model_base,
        dynamic_shortlist_memo,
        active_dynamic_ids,
        ring_delta.as_ref(),
        activation_dtype,
    )?
    else {
        clear_dynamic_shortlist_memo(dynamic_shortlist_memo, generation, activation_dtype);
        return Ok(());
    };
    let active_token_ids = update_or_build_active_token_ids(
        runtime,
        &draft_vocabulary.device_token_ids,
        dynamic_shortlist_memo.active_token_ids.as_ref(),
        active_dynamic_ids,
        ring_delta.as_ref(),
    )?;
    // Left lazy so refreshing the dynamic ring rides the draft lattice's single
    // evaluation instead of inserting an extra blocking GPU sync mid-round.
    store_dynamic_shortlist_memo(
        dynamic_shortlist_memo,
        generation,
        activation_dtype,
        active_dynamic_ids,
        active_token_ids,
        transposed_dynamic.rows_transposed,
        transposed_dynamic.rotation,
    );
    Ok(())
}

fn dequantize_transposed_head_rows(
    model_base: &Qwen3_5ModelBase,
    token_ids: &[u32],
    activation_dtype: MlxDtype,
) -> Result<Option<TransposedDynamicRows>, TextExecutionError> {
    let runtime = model_base.runtime();
    let signed_ids: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let Some(dequantized_outcome) = model_base
        .weights
        .language_model_head_weights
        .dequantized_rows_with_rotation(runtime, &signed_ids)
    else {
        return Ok(None);
    };
    let dequantized = dequantized_outcome?;
    let matched_rows = match_activation_dtype(runtime, dequantized.rows, activation_dtype)?;
    Ok(Some(TransposedDynamicRows {
        rows_transposed: runtime.transpose_axes(&matched_rows, &[1, 0])?,
        rotation: dequantized.rotation,
    }))
}

fn apply_or_rebuild_dynamic_rows(
    model_base: &Qwen3_5ModelBase,
    dynamic_shortlist_memo: &DynamicShortlistDeviceMemo,
    active_dynamic_ids: &[u32],
    ring_delta: Option<&DynamicRingDelta<'_>>,
    activation_dtype: MlxDtype,
) -> Result<Option<TransposedDynamicRows>, TextExecutionError> {
    let runtime = model_base.runtime();
    let (Some(delta), Some(existing_transposed)) = (
        ring_delta,
        dynamic_shortlist_memo.dynamic_rows_transposed.as_ref(),
    ) else {
        return dequantize_transposed_head_rows(model_base, active_dynamic_ids, activation_dtype);
    };
    let mut updated_rows = existing_transposed.retain()?;
    let mut rotation = dynamic_shortlist_memo.dynamic_rows_rotation.clone();
    let hidden_width = updated_rows.shape()[0];
    for &(span_start, span_ids) in &delta.overwritten_spans {
        let Some(span) = dequantize_transposed_head_rows(model_base, span_ids, activation_dtype)?
        else {
            return Ok(None);
        };
        rotation = span.rotation;
        let span_end = (span_start + span_ids.len()) as i32;
        updated_rows = runtime.slice_update(
            &updated_rows,
            &span.rows_transposed,
            &[0, span_start as i32],
            &[hidden_width, span_end],
            &[1, 1],
        )?;
    }
    if !delta.appended_suffix.is_empty() {
        let Some(suffix) =
            dequantize_transposed_head_rows(model_base, delta.appended_suffix, activation_dtype)?
        else {
            return Ok(None);
        };
        rotation = suffix.rotation;
        updated_rows = runtime.concatenate_axis(&[&updated_rows, &suffix.rows_transposed], 1)?;
    }
    Ok(Some(TransposedDynamicRows {
        rows_transposed: updated_rows,
        rotation,
    }))
}

/// Plans incremental column updates (appended suffix and/or in-place circular
/// ring slot overwrites) when fewer than half of `active_dynamic_ids` changed;
/// returns `None` when a single full rebuild is cheaper (first round, dtype
/// change, shrunk slice, or bulk prompt replacement).
fn plan_dynamic_ring_delta<'active>(
    memoized_dynamic_ids: &[u32],
    active_dynamic_ids: &'active [u32],
    memoized_dtype: Option<MlxDtype>,
    activation_dtype: MlxDtype,
    has_existing_rows: bool,
) -> Option<DynamicRingDelta<'active>> {
    if !has_existing_rows
        || memoized_dtype != Some(activation_dtype)
        || memoized_dynamic_ids.is_empty()
        || active_dynamic_ids.len() < memoized_dynamic_ids.len()
    {
        return None;
    }
    let shared_len = memoized_dynamic_ids.len();
    let appended_suffix = &active_dynamic_ids[shared_len..];
    let overwritten_spans = collect_overwritten_spans(
        &memoized_dynamic_ids[..shared_len],
        &active_dynamic_ids[..shared_len],
    );
    let changed_slot_count: usize = overwritten_spans
        .iter()
        .map(|(_, span)| span.len())
        .sum::<usize>()
        + appended_suffix.len();
    if changed_slot_count == 0 || changed_slot_count * 2 >= active_dynamic_ids.len() {
        return None;
    }
    Some(DynamicRingDelta {
        overwritten_spans,
        appended_suffix,
    })
}

fn collect_overwritten_spans<'active>(
    previous_ids: &[u32],
    current_ids: &'active [u32],
) -> Vec<(usize, &'active [u32])> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    while cursor < current_ids.len() {
        if previous_ids[cursor] == current_ids[cursor] {
            cursor += 1;
            continue;
        }
        let span_start = cursor;
        while cursor < current_ids.len() && previous_ids[cursor] != current_ids[cursor] {
            cursor += 1;
        }
        spans.push((span_start, &current_ids[span_start..cursor]));
    }
    spans
}

fn store_dynamic_shortlist_memo(
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo,
    generation: u64,
    activation_dtype: MlxDtype,
    active_dynamic_ids: &[u32],
    active_token_ids: MlxArray,
    dynamic_rows_transposed: MlxArray,
    dynamic_rows_rotation: Option<Rc<HadamardRotation>>,
) {
    dynamic_shortlist_memo.memoized_generation = Some(generation);
    dynamic_shortlist_memo.memoized_dtype = Some(activation_dtype);
    dynamic_shortlist_memo.memoized_dynamic_ids.clear();
    dynamic_shortlist_memo
        .memoized_dynamic_ids
        .extend_from_slice(active_dynamic_ids);
    dynamic_shortlist_memo.active_token_ids = Some(active_token_ids);
    dynamic_shortlist_memo.dynamic_rows_transposed = Some(dynamic_rows_transposed);
    dynamic_shortlist_memo.dynamic_rows_rotation = dynamic_rows_rotation;
    dynamic_shortlist_memo.dynamic_row_count = active_dynamic_ids.len() as i32;
}

fn clear_dynamic_shortlist_memo(
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo,
    generation: u64,
    activation_dtype: MlxDtype,
) {
    dynamic_shortlist_memo.memoized_generation = Some(generation);
    dynamic_shortlist_memo.memoized_dtype = Some(activation_dtype);
    dynamic_shortlist_memo.memoized_dynamic_ids.clear();
    dynamic_shortlist_memo.active_token_ids = None;
    dynamic_shortlist_memo.dynamic_rows_transposed = None;
    dynamic_shortlist_memo.dynamic_rows_rotation = None;
    dynamic_shortlist_memo.dynamic_row_count = 0;
}

fn match_activation_dtype(
    runtime: &MlxRuntime,
    rows: MlxArray,
    activation_dtype: MlxDtype,
) -> Result<MlxArray, TextExecutionError> {
    if rows.dtype() == activation_dtype {
        Ok(rows)
    } else {
        Ok(runtime.astype(&rows, activation_dtype)?)
    }
}

fn update_or_build_active_token_ids(
    runtime: &MlxRuntime,
    static_device_token_ids: &MlxArray,
    existing_active_token_ids: Option<&MlxArray>,
    active_dynamic_ids: &[u32],
    ring_delta: Option<&DynamicRingDelta<'_>>,
) -> Result<MlxArray, TextExecutionError> {
    let (Some(delta), Some(existing_ids)) = (ring_delta, existing_active_token_ids) else {
        return build_padded_active_token_ids(runtime, static_device_token_ids, active_dynamic_ids);
    };
    let base_token_count = static_device_token_ids.shape()[0];
    let mut updated_ids = existing_ids.retain()?;
    for &(span_start, span_ids) in &delta.overwritten_spans {
        let span_array = runtime.array_from_u32(span_ids, &[span_ids.len() as i32])?;
        let start_offset = base_token_count + span_start as i32;
        let stop_offset = start_offset + span_ids.len() as i32;
        updated_ids = runtime.slice_update(
            &updated_ids,
            &span_array,
            &[start_offset],
            &[stop_offset],
            &[1],
        )?;
    }
    if !delta.appended_suffix.is_empty() {
        let suffix_start = active_dynamic_ids.len() - delta.appended_suffix.len();
        let suffix_array =
            runtime.array_from_u32(delta.appended_suffix, &[delta.appended_suffix.len() as i32])?;
        let start_offset = base_token_count + suffix_start as i32;
        let stop_offset = start_offset + delta.appended_suffix.len() as i32;
        updated_ids = runtime.slice_update(
            &updated_ids,
            &suffix_array,
            &[start_offset],
            &[stop_offset],
            &[1],
        )?;
    }
    Ok(updated_ids)
}

fn build_padded_active_token_ids(
    runtime: &MlxRuntime,
    static_device_token_ids: &MlxArray,
    active_dynamic_ids: &[u32],
) -> Result<MlxArray, TextExecutionError> {
    let mut padded_ids = vec![0_u32; DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY];
    padded_ids[..active_dynamic_ids.len()].copy_from_slice(active_dynamic_ids);
    let dynamic_id_array =
        runtime.array_from_u32(&padded_ids, &[DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY as i32])?;
    Ok(runtime.concatenate_axis(&[static_device_token_ids, &dynamic_id_array], 0)?)
}

fn combine_static_and_padded_dynamic_logits(
    runtime: &MlxRuntime,
    hidden_rows: &MlxArray,
    static_logits: &MlxArray,
    dynamic_rows_transposed: Option<&MlxArray>,
    dynamic_row_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    let Some(dynamic_rows_transposed) = dynamic_rows_transposed else {
        return Ok(static_logits.retain()?);
    };
    let dynamic_logits = runtime.matmul(hidden_rows, dynamic_rows_transposed)?;
    let matched_dynamic = if dynamic_logits.dtype() == static_logits.dtype() {
        dynamic_logits
    } else {
        runtime.astype(&dynamic_logits, static_logits.dtype())?
    };
    let pad_columns = DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY as i32 - dynamic_row_count;
    if pad_columns > 0 {
        let slot_count = static_logits.shape()[1];
        let neg_inf = runtime.astype(
            &runtime.array_from_f32(&[f32::NEG_INFINITY], &[])?,
            static_logits.dtype(),
        )?;
        let padding = runtime.broadcast_to(&neg_inf, &[1, slot_count, pad_columns])?;
        Ok(runtime.concatenate_axis(&[static_logits, &matched_dynamic, &padding], -1)?)
    } else {
        Ok(runtime.concatenate_axis(&[static_logits, &matched_dynamic], -1)?)
    }
}

#[cfg(test)]
mod tests {
    use mlx_bridge::MlxDtype;

    use super::{DynamicRingDelta, plan_dynamic_ring_delta};

    #[test]
    fn should_plan_incremental_append_and_circular_overwrite_deltas_for_dynamic_ring() {
        // Positive 1: pure append with matching dtype and <50% changed slots.
        assert_eq!(
            plan_dynamic_ring_delta(
                &[100_001, 100_002, 100_003],
                &[100_001, 100_002, 100_003, 100_004],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true,
            ),
            Some(DynamicRingDelta {
                overwritten_spans: Vec::new(),
                appended_suffix: &[100_004][..],
            })
        );
        // Positive 2: circular ring wrap-around overwriting 1 slot at capacity.
        assert_eq!(
            plan_dynamic_ring_delta(
                &[100_001, 100_002, 100_003, 100_004],
                &[100_099, 100_002, 100_003, 100_004],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true,
            ),
            Some(DynamicRingDelta {
                overwritten_spans: vec![(0, &[100_099][..])],
                appended_suffix: &[],
            })
        );
    }

    #[test]
    fn should_reject_incremental_ring_delta_on_boundary_and_negative_inputs() {
        // Boundary: >=50% changed slots, empty memo, unchanged slice, or no matrix.
        assert_eq!(
            plan_dynamic_ring_delta(
                &[100_001, 100_002],
                &[100_099, 100_002],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true,
            ),
            None
        );
        assert_eq!(
            plan_dynamic_ring_delta(
                &[],
                &[100_001],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true
            ),
            None
        );
        assert_eq!(
            plan_dynamic_ring_delta(
                &[100_001, 100_002, 100_003],
                &[100_001, 100_002, 100_003],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true,
            ),
            None
        );
        assert_eq!(
            plan_dynamic_ring_delta(
                &[100_001, 100_002, 100_003],
                &[100_001, 100_002, 100_003, 100_004],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                false,
            ),
            None
        );
        // Negative: dtype change or shrunk slice forces full rebuild.
        assert_eq!(
            plan_dynamic_ring_delta(
                &[100_001, 100_002, 100_003],
                &[100_001, 100_002, 100_003, 100_004],
                Some(MlxDtype::Float16),
                MlxDtype::BFloat16,
                true,
            ),
            None
        );
        assert_eq!(
            plan_dynamic_ring_delta(
                &[100_001, 100_002, 100_003],
                &[100_001, 100_002],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true,
            ),
            None
        );
    }
}
