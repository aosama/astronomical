//! Re-exports of family-neutral MoE routing helpers from `model-primitives`.

pub use model_primitives::moe_decode_gemv::routing::{
    moe_restore_expert_assignment_order as qwen3_5_moe_restore_expert_assignment_order,
    moe_route_experts as qwen3_5_moe_route_experts,
    moe_sort_expert_assignments as qwen3_5_moe_sort_expert_assignments,
    moe_sorted_expert_weighted_sum as qwen3_5_moe_sorted_expert_weighted_sum,
    moe_sorted_expert_weighted_sum_kernel as qwen3_5_moe_sorted_expert_weighted_sum_kernel,
    moe_unsorted_expert_weighted_sum as qwen3_5_moe_unsorted_expert_weighted_sum,
};
