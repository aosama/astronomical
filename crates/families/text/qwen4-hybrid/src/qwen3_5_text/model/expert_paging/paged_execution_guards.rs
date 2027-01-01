//! Pure fused-MoE eligibility checks and projection slices for paged expert execution.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::model::paged_execution::PageSlots;
use crate::qwen3_5_text::sparse_experts::ExpertAssignmentOrder;

/// Activation rows, route indices, and assignment ordering shared by every
/// streamed projection arm, so each arm's parameters describe only its
/// weight layout.
pub(in crate::qwen3_5_text::model) struct StreamedProjectionInputs<'a> {
    pub(in crate::qwen3_5_text::model) projection_activations: &'a MlxArray,
    pub(in crate::qwen3_5_text::model) selected_expert_indices: &'a MlxArray,
    pub(in crate::qwen3_5_text::model) assignment_order: ExpertAssignmentOrder,
}

/// The packed affine quantization arrays one streamed projection reads.
pub(in crate::qwen3_5_text::model) struct QuantizedProjectionSlices<'a> {
    pub(in crate::qwen3_5_text::model) packed_weight: &'a MlxArray,
    pub(in crate::qwen3_5_text::model) quantization_scales: &'a MlxArray,
    pub(in crate::qwen3_5_text::model) quantization_biases: &'a MlxArray,
    pub(in crate::qwen3_5_text::model) quantization_group_size: i32,
    pub(in crate::qwen3_5_text::model) quantization_bits: i32,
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
/// table (`LookedUp`, or a complete/optimistic `RemappedOnDevice` table) whose
/// 1-expert views amortize across tokens, and false for ephemeral per-token
/// streamed subsets where materializing views would add one blocking GPU sync
/// per layer.
#[must_use]
pub(in crate::qwen3_5_text::model) const fn is_page_slot_source_eligible_for_fused_moe(
    page_slots: &PageSlots<'_>,
) -> bool {
    match page_slots {
        PageSlots::LookedUp(_) => true,
        PageSlots::RemappedOnDevice {
            is_persistent_table,
            ..
        } => *is_persistent_table,
    }
}
