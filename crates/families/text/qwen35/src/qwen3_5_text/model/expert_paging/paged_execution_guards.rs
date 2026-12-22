//! Pure decode-row and fused-MoE eligibility checks for paged expert execution.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::model::paged_execution::PageSlots;

/// Returns the activation rows a single decode token presents to the fused
/// gathered projection kernel, or `None` for a multi-token forward.
///
/// The unsorted decode path carries one activation row shared by every
/// assignment (`[1, 1, 1, width]`); the sorted path carries one row per
/// assignment (`[assignments, 1, width]`). Both flatten to `[rows, width]`
/// with `rows` equal to one or to the assignment count. A chunk of several
/// tokens has more assignments than one token routes, and keeps the
/// materializing path: the kernel is a matrix-vector product and the
/// chunk's matrix multiply belongs on `gather_mm`.
pub(in crate::qwen3_5_text::model) fn decode_token_activation_rows(
    runtime: &MlxRuntime,
    projection_activations: &MlxArray,
    selected_expert_indices: &MlxArray,
    experts_per_token: usize,
) -> Result<Option<MlxArray>, TextExecutionError> {
    let activation_shape = projection_activations.shape();
    let Some(&input_width) = activation_shape.last() else {
        return Ok(None);
    };
    if input_width <= 0 {
        return Ok(None);
    }
    let activation_row_count = projection_activations.element_count() / input_width as usize;
    let assignment_count = selected_expert_indices.element_count();
    if assignment_count == 0 || assignment_count > experts_per_token {
        return Ok(None);
    }
    if activation_row_count != 1 && activation_row_count != assignment_count {
        return Ok(None);
    }
    Ok(Some(runtime.reshape(
        projection_activations,
        &[activation_row_count as i32, input_width],
    )?))
}

/// True when a paged MoE forward has a decode/verify row count handled by the
/// fused MoE kernels (`1..=16`). Checked before materializing single-expert
/// views so prefill chunks never trigger blocking view evaluations (#3042).
#[must_use]
pub(in crate::qwen3_5_text::model) const fn is_paged_row_count_eligible_for_fused_moe(
    token_count: i32,
) -> bool {
    token_count >= 1
        && token_count
            <= crate::qwen3_5_core::model_math::fused_moe_decode::FUSED_MOE_MAX_WINDOW_ROWS
}

/// True when the page slot source backs a persistent `astro_expert_cache`
/// table (`LookedUp`) whose 1-expert views amortize across tokens, and false
/// for ephemeral per-token streamed subsets (`RemappedOnDevice`) where
/// materializing views would add one blocking GPU sync per layer.
#[must_use]
pub(in crate::qwen3_5_text::model) const fn is_page_slot_source_eligible_for_fused_moe(
    page_slots: &PageSlots<'_>,
) -> bool {
    matches!(page_slots, PageSlots::LookedUp(_))
}
