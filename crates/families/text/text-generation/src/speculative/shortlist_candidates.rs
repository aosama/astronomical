//! Two-tier DFlash2 output-head shortlist scoring: combines a headroom-sized
//! static high-frequency draft vocabulary with a per-session dynamic context
//! FIFO ring (up to 1,024 unlisted prompt/reply tokens) so DFlash2 avoids
//! scoring the full output head while keeping dynamic identifiers, paths, and
//! domain vocabulary active (issues #3172, #3441, #3645).
//!
//! Static logits stay at the DRAM-ceiling matmul layout (`register_ordered` or
//! MLX affine QMM — fusing top-K into the 4-bit register-ordered matmul was
//! profiled as +7% to +37% GPU slower because extra SRAM/barriers hurt
//! occupancy on an already bandwidth-bound matmul), while
//! `shortlist_logits_top_k_with_dynamic_merge` scans `static_logits` directly
//! and merges per-chunk winners with the unpadded dynamic ring + inline global
//! token-ID mapping in one Metal pass (`-4.8%` to `-8.2%` wall, `16 -> 7`
//! nodes, zero `-inf` padding, zero `concatenate_axis`, zero `take_axis`).

use std::any::Any;

use engine_core::speculative_decoding::dflash_drafter::{
    DEFAULT_DYNAMIC_CONTEXT_RING_CAPACITY, DynamicContextShortlist, SlotCandidates,
};
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::gpu_token_sampling::{
    TokenSamplingError, shortlist_logits_top_k_with_dynamic_merge,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::draft_round_target::DraftShortlistDeviceState;
use crate::execution_error::TextExecutionError;

/// Return type of [`DraftShortlistTarget::dequantized_transposed_head_rows`].
pub type DynamicHeadRowsResult<Rotation> =
    Result<Option<TransposedDynamicRows<Rotation>>, TextExecutionError>;

/// Transposed `[hidden, count]` dynamic output-head columns and an optional
/// family-specific activation rotation handle.
pub struct TransposedDynamicRows<Rotation> {
    pub rows_transposed: MlxArray,
    pub rotation: Option<Rotation>,
}

/// Casts dequantized dynamic output-head `rows` to `activation_dtype` when
/// needed and transposes them to `[hidden, count]` for shortlist scoring.
pub fn match_dtype_and_transpose_dynamic_rows<Rotation>(
    runtime: &MlxRuntime,
    rows: MlxArray,
    activation_dtype: MlxDtype,
    rotation: Option<Rotation>,
) -> Result<TransposedDynamicRows<Rotation>, TextExecutionError> {
    let matched = if rows.dtype() == activation_dtype {
        rows
    } else {
        runtime.astype(&rows, activation_dtype)?
    };
    let rows_transposed = runtime.transpose_axes(&matched, &[1, 0])?;
    Ok(TransposedDynamicRows {
        rows_transposed,
        rotation,
    })
}

/// Defines a `DraftShortlistTarget` adapter struct wrapping a model reference,
/// static token-ID vector, and static head-logits closure.
#[macro_export]
macro_rules! define_hybrid_shortlist_target {
    (
        struct = $target_ty:ident,
        model = $model_ty:ty,
        rotation = $rotation_ty:ty,
        apply_rotation = |$self_rot:ident, $rot:ident, $rows_in:ident| $apply_body:block,
        dequantize = |$self_deq:ident, $ids:ident, $dtype:ident| $deq_body:block
    ) => {
        pub struct $target_ty<'model> {
            pub model: &'model $model_ty,
            pub static_token_ids: &'model mlx_bridge::MlxArray,
            pub static_head_logits: &'model dyn Fn(
                &mlx_bridge::MlxArray,
            ) -> Result<
                mlx_bridge::MlxArray,
                $crate::execution_error::TextExecutionError,
            >,
        }

        impl $crate::speculative::shortlist_candidates::DraftShortlistTarget for $target_ty<'_> {
            type Rotation = $rotation_ty;

            fn runtime(&self) -> &runtime_integration::MlxRuntime {
                &self.model.runtime
            }

            fn static_token_ids(&self) -> &mlx_bridge::MlxArray {
                self.static_token_ids
            }

            fn static_shortlist_logits(
                &self,
                hidden_rows: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                (self.static_head_logits)(hidden_rows)
            }

            fn apply_dynamic_rotation(
                &self,
                $rot: &Self::Rotation,
                $rows_in: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $crate::execution_error::TextExecutionError> {
                let $self_rot = self;
                $apply_body
            }

            fn dequantized_transposed_head_rows(
                &self,
                $ids: &[i32],
                $dtype: mlx_bridge::MlxDtype,
            ) -> Result<
                Option<
                    $crate::speculative::shortlist_candidates::TransposedDynamicRows<
                        Self::Rotation,
                    >,
                >,
                $crate::execution_error::TextExecutionError,
            > {
                let $self_deq = self;
                $deq_body
            }
        }
    };
}

/// Family-agnostic hooks for scoring the static draft shortlist head and
/// dequantizing dynamic context output-head columns.
pub trait DraftShortlistTarget {
    /// Family-specific rotation handle applied to activations before dynamic
    /// output-head matmul (for example, `Rc<HadamardRotation>` on folded packs).
    type Rotation: Clone + 'static;

    /// Graphics-processor runtime owning the shortlist tensors.
    fn runtime(&self) -> &MlxRuntime;

    /// Device-resident uint32 global token IDs corresponding to each column of
    /// [`Self::static_shortlist_logits`].
    fn static_token_ids(&self) -> &MlxArray;

    /// Projects `hidden_rows` (`[1, slots, H]`) through the static shortlist
    /// output head.
    fn static_shortlist_logits(
        &self,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError>;

    /// Optionally rotates `hidden_rows` using `rotation` prior to multiplying
    /// against the dynamic output-head columns. Families without activation
    /// rotations inherit the default pass-through implementation.
    fn apply_dynamic_rotation(
        &self,
        _rotation: &Self::Rotation,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(hidden_rows.retain()?)
    }

    /// Dequantizes output-head rows for `signed_ids` into `activation_dtype`,
    /// transposes them to `[hidden, count]`, and returns any paired rotation.
    /// Returning `None` disables the dynamic ring when the head format cannot
    /// dequantize individual rows.
    fn dequantized_transposed_head_rows(
        &self,
        signed_ids: &[i32],
        activation_dtype: MlxDtype,
    ) -> DynamicHeadRowsResult<Self::Rotation>;
}

/// Memoizes the dynamic context ring's gathered output-head rows and compact
/// `[dynamic_row_count]` global token-ID array across draft rounds, refreshing
/// lazily (no extra blocking evaluation) only when an unlisted token enters
/// the ring or the activation dtype changes.
pub struct DynamicShortlistDeviceMemo<Rotation: Clone + 'static> {
    memoized_generation: Option<u64>,
    memoized_dtype: Option<MlxDtype>,
    memoized_dynamic_ids: Vec<u32>,
    dynamic_token_ids: Option<MlxArray>,
    dynamic_rows_transposed: Option<MlxArray>,
    dynamic_rows_rotation: Option<Rotation>,
    dynamic_row_count: i32,
}

impl<Rotation: Clone + 'static> Default for DynamicShortlistDeviceMemo<Rotation> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Rotation: Clone + 'static> DynamicShortlistDeviceMemo<Rotation> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            memoized_generation: None,
            memoized_dtype: None,
            memoized_dynamic_ids: Vec::new(),
            dynamic_token_ids: None,
            dynamic_rows_transposed: None,
            dynamic_rows_rotation: None,
            dynamic_row_count: 0,
        }
    }

    /// Bytes currently held by the memoized dynamic output-head rows and
    /// dynamic token-ID map for `MemoryLedger` request-state accounting.
    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        let dynamic_id_bytes = self
            .dynamic_token_ids
            .as_ref()
            .map_or(0, |array| u64::try_from(array.byte_count()).unwrap_or(0));
        let row_bytes = self
            .dynamic_rows_transposed
            .as_ref()
            .map_or(0, |array| u64::try_from(array.byte_count()).unwrap_or(0));
        dynamic_id_bytes.saturating_add(row_bytes)
    }
}

impl<Rotation: Clone + 'static> DraftShortlistDeviceState for DynamicShortlistDeviceMemo<Rotation> {
    fn payload_byte_count(&self) -> u64 {
        Self::payload_byte_count(self)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Scores `hidden_rows` (`[1, slots, H]`) against the static shortlist plus
/// any unlisted tokens in `dynamic_shortlist`, extracts the top
/// `candidate_count` `(global_token_id, float32_logit)` pairs per slot
/// directly on the GPU without `-inf` padding, `concatenate_axis`, or
/// `take_axis`, and returns `SlotCandidates` ready for lattice construction.
pub fn score_shortlist_candidates<Target: DraftShortlistTarget>(
    target: &Target,
    dynamic_shortlist: Option<&DynamicContextShortlist>,
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo<Target::Rotation>,
    hidden_rows: &MlxArray,
    candidate_count: i32,
) -> Result<SlotCandidates, TextExecutionError> {
    let static_logits = target.static_shortlist_logits(hidden_rows)?;
    let dynamic_logits = if let Some(shortlist) =
        dynamic_shortlist.filter(|shortlist| !shortlist.dynamic_token_ids().is_empty())
    {
        refresh_dynamic_shortlist_memo_if_dirty(
            target,
            shortlist,
            dynamic_shortlist_memo,
            hidden_rows.dtype(),
        )?;
        compute_dynamic_ring_logits(target, dynamic_shortlist_memo, hidden_rows)?
    } else {
        None
    };
    let dynamic_pair = match (
        dynamic_logits.as_ref(),
        dynamic_shortlist_memo.dynamic_token_ids.as_ref(),
    ) {
        (Some(logits), Some(ids)) => Some((logits, ids)),
        _ => None,
    };
    let (token_ids, logits) = shortlist_logits_top_k_with_dynamic_merge(
        target.runtime(),
        &static_logits,
        target.static_token_ids(),
        dynamic_pair,
        candidate_count,
    )
    .map_err(shortlist_top_k_error)?;
    Ok(SlotCandidates { token_ids, logits })
}

fn compute_dynamic_ring_logits<Target: DraftShortlistTarget>(
    target: &Target,
    dynamic_shortlist_memo: &DynamicShortlistDeviceMemo<Target::Rotation>,
    hidden_rows: &MlxArray,
) -> Result<Option<MlxArray>, TextExecutionError> {
    let Some(dynamic_rows_transposed) = dynamic_shortlist_memo.dynamic_rows_transposed.as_ref()
    else {
        return Ok(None);
    };
    let rotated_input;
    let effective_rows = match dynamic_shortlist_memo.dynamic_rows_rotation.as_ref() {
        Some(rotation) => {
            rotated_input = target.apply_dynamic_rotation(rotation, hidden_rows)?;
            &rotated_input
        }
        None => hidden_rows,
    };
    Ok(Some(
        target
            .runtime()
            .matmul(effective_rows, dynamic_rows_transposed)?,
    ))
}

fn shortlist_top_k_error(top_k_error: TokenSamplingError) -> TextExecutionError {
    TextExecutionError::Runtime(MlxRuntimeError::RuntimeOperation {
        operation: "shortlist vocabulary top-k",
        description: top_k_error.to_string(),
    })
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

fn refresh_dynamic_shortlist_memo_if_dirty<Target: DraftShortlistTarget>(
    target: &Target,
    shortlist: &DynamicContextShortlist,
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo<Target::Rotation>,
    activation_dtype: MlxDtype,
) -> Result<(), TextExecutionError> {
    let generation = shortlist.generation();
    if dynamic_shortlist_memo.memoized_generation == Some(generation)
        && dynamic_shortlist_memo.memoized_dtype == Some(activation_dtype)
    {
        return Ok(());
    }
    let runtime = target.runtime();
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
        target,
        dynamic_shortlist_memo,
        active_dynamic_ids,
        ring_delta.as_ref(),
        activation_dtype,
    )?
    else {
        clear_dynamic_shortlist_memo(dynamic_shortlist_memo, generation, activation_dtype);
        return Ok(());
    };
    let dynamic_token_ids =
        runtime.array_from_u32(active_dynamic_ids, &[active_dynamic_ids.len() as i32])?;
    // Left lazy so refreshing the dynamic ring rides the draft lattice's single
    // evaluation instead of inserting an extra blocking GPU sync mid-round.
    store_dynamic_shortlist_memo(
        dynamic_shortlist_memo,
        generation,
        activation_dtype,
        active_dynamic_ids,
        dynamic_token_ids,
        transposed_dynamic.rows_transposed,
        transposed_dynamic.rotation,
    );
    Ok(())
}

fn dequantize_head_rows<Target: DraftShortlistTarget>(
    target: &Target,
    token_ids: &[u32],
    activation_dtype: MlxDtype,
) -> Result<Option<TransposedDynamicRows<Target::Rotation>>, TextExecutionError> {
    let signed_ids: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    target.dequantized_transposed_head_rows(&signed_ids, activation_dtype)
}

fn apply_or_rebuild_dynamic_rows<Target: DraftShortlistTarget>(
    target: &Target,
    dynamic_shortlist_memo: &DynamicShortlistDeviceMemo<Target::Rotation>,
    active_dynamic_ids: &[u32],
    ring_delta: Option<&DynamicRingDelta<'_>>,
    activation_dtype: MlxDtype,
) -> Result<Option<TransposedDynamicRows<Target::Rotation>>, TextExecutionError> {
    let runtime = target.runtime();
    let (Some(delta), Some(existing_transposed)) = (
        ring_delta,
        dynamic_shortlist_memo.dynamic_rows_transposed.as_ref(),
    ) else {
        return dequantize_head_rows(target, active_dynamic_ids, activation_dtype);
    };
    let mut updated_rows = existing_transposed.retain()?;
    let mut rotation = dynamic_shortlist_memo.dynamic_rows_rotation.clone();
    let hidden_width = updated_rows.shape()[0];
    for &(span_start, span_ids) in &delta.overwritten_spans {
        let Some(span) = dequantize_head_rows(target, span_ids, activation_dtype)? else {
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
        let Some(suffix) = dequantize_head_rows(target, delta.appended_suffix, activation_dtype)?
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

#[allow(clippy::too_many_arguments)]
fn store_dynamic_shortlist_memo<Rotation: Clone + 'static>(
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo<Rotation>,
    generation: u64,
    activation_dtype: MlxDtype,
    active_dynamic_ids: &[u32],
    dynamic_token_ids: MlxArray,
    dynamic_rows_transposed: MlxArray,
    dynamic_rows_rotation: Option<Rotation>,
) {
    dynamic_shortlist_memo.memoized_generation = Some(generation);
    dynamic_shortlist_memo.memoized_dtype = Some(activation_dtype);
    dynamic_shortlist_memo.memoized_dynamic_ids.clear();
    dynamic_shortlist_memo
        .memoized_dynamic_ids
        .extend_from_slice(active_dynamic_ids);
    dynamic_shortlist_memo.dynamic_token_ids = Some(dynamic_token_ids);
    dynamic_shortlist_memo.dynamic_rows_transposed = Some(dynamic_rows_transposed);
    dynamic_shortlist_memo.dynamic_rows_rotation = dynamic_rows_rotation;
    dynamic_shortlist_memo.dynamic_row_count = active_dynamic_ids.len() as i32;
}

fn clear_dynamic_shortlist_memo<Rotation: Clone + 'static>(
    dynamic_shortlist_memo: &mut DynamicShortlistDeviceMemo<Rotation>,
    generation: u64,
    activation_dtype: MlxDtype,
) {
    dynamic_shortlist_memo.memoized_generation = Some(generation);
    dynamic_shortlist_memo.memoized_dtype = Some(activation_dtype);
    dynamic_shortlist_memo.memoized_dynamic_ids.clear();
    dynamic_shortlist_memo.dynamic_token_ids = None;
    dynamic_shortlist_memo.dynamic_rows_transposed = None;
    dynamic_shortlist_memo.dynamic_rows_rotation = None;
    dynamic_shortlist_memo.dynamic_row_count = 0;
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
