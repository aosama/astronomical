//! Re-exports of family-neutral MoE expert output combination from `model-primitives`.

pub use model_primitives::moe_decode_gemv::output_combination::{
    combine_sparse_and_shared_experts, moe_combine_experts as qwen3_5_moe_combine_experts,
};
