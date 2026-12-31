//! Fused 1..16-row MoE decode GEMV, routing, output combination, and fused
//! sorted/shared-expert combination Metal kernels.

pub mod fused_moe_decode;
pub mod fused_moe_decode_plan;
pub mod fused_moe_decode_proof;
pub mod output_combination;
pub mod routing;
pub mod sorted_expert_shared_combination;
#[cfg(test)]
mod sorted_expert_shared_combination_tests;

pub use fused_moe_decode::{
    FUSED_MOE_MAX_WINDOW_ROWS, FusedMoeDecodeKernels, FusedMoeLayerOutput,
    FusedMoeSingleExpertViews, MoeFeedForwardWeightViews, MoeRouterWeightView,
    SingleExpertProjectionView,
};
pub use fused_moe_decode_plan::{
    PendingSingleExpertViews, build_single_expert_views, prepare_single_expert_view_slices,
    uses_mlx_qmv_fast_layout,
};
pub use fused_moe_decode_proof::proven_fused_moe_decode_kernels;
pub use output_combination::{combine_sparse_and_shared_experts, moe_combine_experts};
pub use routing::{
    moe_restore_expert_assignment_order, moe_route_experts, moe_sort_expert_assignments,
    moe_sorted_expert_weighted_sum, moe_sorted_expert_weighted_sum_kernel,
    moe_unsorted_expert_weighted_sum,
};
pub use sorted_expert_shared_combination::{
    SortedExpertSharedCombinationInputs, can_fuse_sorted_expert_shared_combination,
    fused_sorted_expert_shared_combination_if_proven, sorted_expert_shared_combination,
    sorted_expert_shared_combination_kernel,
};
