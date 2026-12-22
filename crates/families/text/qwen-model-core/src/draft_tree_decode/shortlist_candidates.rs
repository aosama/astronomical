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
    let append_delta = append_delta_token_ids(
        &dynamic_shortlist_memo.memoized_dynamic_ids,
        active_dynamic_ids,
        dynamic_shortlist_memo.memoized_dtype,
        activation_dtype,
        dynamic_shortlist_memo.dynamic_rows_transposed.is_some(),
    );
    let ids_to_dequantize = append_delta.unwrap_or(active_dynamic_ids);
    let signed_ids_to_dequantize: Vec<i32> =
        ids_to_dequantize.iter().map(|id| *id as i32).collect();
    let Some(dequantized_rows_outcome) = model_base
        .weights
        .language_model_head_weights
        .dequantized_rows_with_rotation(runtime, &signed_ids_to_dequantize)
    else {
        clear_dynamic_shortlist_memo(dynamic_shortlist_memo, generation, activation_dtype);
        return Ok(());
    };
    let dequantized = dequantized_rows_outcome?;
    let matched_rows = match_activation_dtype(runtime, dequantized.rows, activation_dtype)?;
    let new_rows_transposed = runtime.transpose_axes(&matched_rows, &[1, 0])?;
    let dynamic_rows_transposed = match (
        append_delta.is_some(),
        dynamic_shortlist_memo.dynamic_rows_transposed.as_ref(),
    ) {
        (true, Some(existing_transposed)) => {
            // Append only the newly seen rows instead of re-dequantizing the full
            // 1,024-row ring whenever an unlisted word enters prose (#3441).
            runtime.concatenate_axis(&[existing_transposed, &new_rows_transposed], 1)?
        }
        _ => new_rows_transposed,
    };
    let active_token_ids = build_padded_active_token_ids(
        runtime,
        &draft_vocabulary.device_token_ids,
        active_dynamic_ids,
    )?;
    // Left lazy so refreshing the dynamic ring rides the draft lattice's single
    // evaluation instead of inserting an extra blocking GPU sync mid-round.
    store_dynamic_shortlist_memo(
        dynamic_shortlist_memo,
        generation,
        activation_dtype,
        active_dynamic_ids,
        active_token_ids,
        dynamic_rows_transposed,
        dequantized.rotation,
    );
    Ok(())
}

/// Returns the newly appended suffix of `active_dynamic_ids` when the dynamic
/// ring only grew in place with matching dtype and a live device matrix;
/// returns `None` when a full rebuild is needed (first load, dtype change,
/// or circular ring eviction).
fn append_delta_token_ids<'active>(
    memoized_dynamic_ids: &[u32],
    active_dynamic_ids: &'active [u32],
    memoized_dtype: Option<MlxDtype>,
    activation_dtype: MlxDtype,
    has_existing_rows: bool,
) -> Option<&'active [u32]> {
    if !has_existing_rows
        || memoized_dtype != Some(activation_dtype)
        || memoized_dynamic_ids.is_empty()
        || active_dynamic_ids.len() <= memoized_dynamic_ids.len()
        || !active_dynamic_ids.starts_with(memoized_dynamic_ids)
    {
        return None;
    }
    Some(&active_dynamic_ids[memoized_dynamic_ids.len()..])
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

    use super::append_delta_token_ids;

    #[test]
    fn should_return_incremental_append_delta_only_when_ring_grows_in_place() {
        // Positive: pure append with matching dtype and live device matrix.
        assert_eq!(
            append_delta_token_ids(
                &[100_001, 100_002],
                &[100_001, 100_002, 100_003],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true,
            ),
            Some(&[100_003][..])
        );
        // Boundary: empty memo, unchanged slice, or missing device matrix forces full rebuild.
        assert_eq!(
            append_delta_token_ids(
                &[],
                &[100_001],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true
            ),
            None
        );
        assert_eq!(
            append_delta_token_ids(
                &[100_001],
                &[100_001],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true
            ),
            None
        );
        assert_eq!(
            append_delta_token_ids(
                &[100_001],
                &[100_001, 100_002],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                false,
            ),
            None
        );
        // Negative: dtype change or circular ring overwrite forces full rebuild.
        assert_eq!(
            append_delta_token_ids(
                &[100_001],
                &[100_001, 100_002],
                Some(MlxDtype::Float16),
                MlxDtype::BFloat16,
                true,
            ),
            None
        );
        assert_eq!(
            append_delta_token_ids(
                &[100_001, 100_002],
                &[100_099, 100_002, 100_003],
                Some(MlxDtype::BFloat16),
                MlxDtype::BFloat16,
                true,
            ),
            None
        );
    }
}
