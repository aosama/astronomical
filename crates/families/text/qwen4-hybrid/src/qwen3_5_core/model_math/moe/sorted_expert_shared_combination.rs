//! Re-exports of family-neutral fused sorted/shared-expert combination from
//! `model-primitives`.

pub use model_primitives::moe_decode_gemv::sorted_expert_shared_combination::{
    SortedExpertSharedCombinationInputs, can_fuse_sorted_expert_shared_combination,
    fused_sorted_expert_shared_combination_if_proven,
    sorted_expert_shared_combination as qwen3_5_sorted_expert_shared_combination,
    sorted_expert_shared_combination_kernel as qwen3_5_sorted_expert_shared_combination_kernel,
};
