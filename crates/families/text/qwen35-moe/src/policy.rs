//! Explicit [`FamilyExecutionPolicy`] for `qwen35-moe`.
//!
//! - M5+ GPUs use `4,096`-token in-memory prompt chunks (measured +7.6% faster
//!   on 15K coding prompts by filling tiled sorted-expert gathers; older GPUs
//!   keep `2,048`), while SSD streaming uses `4,096` to amortize page reads.
//! - `use_register_ordered_projections_for_draft_tree` is explicitly `false`:
//!   `cargo measure ornith-122b-verify-ceilings` proved MLX's 4-bit
//!   `affine_qmv_nax` is already data-movement bound at 4-8 MoE verify rows
//!   (tying `RowBatchedMatmulKernels` at 4 rows and winning at 1 row).
//! - `use_row_exact_tree_attention` stays `true` so wide-GQA MoE models
//!   (`query_group = 8` on 35B-A3B and `16` on Ornith-122B) read the KV slab
//!   once per verify round instead of 2-4x.

use text_generation::{FamilyExecutionPolicy, PromptChunkGpu};

pub const QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS: [usize; 5] = [1, 2, 4, 6, 8];

/// Resolves the explicit [`FamilyExecutionPolicy`] for `qwen35-moe` on `gpu`.
#[must_use]
pub const fn resolve_qwen35_moe_execution_policy(gpu: PromptChunkGpu) -> FamilyExecutionPolicy {
    let in_memory_chunk_tokens = match gpu {
        PromptChunkGpu::M5OrNewer => 4_096,
        PromptChunkGpu::OlderThanM5 | PromptChunkGpu::CpuOnly => 2_048,
    };
    FamilyExecutionPolicy {
        in_memory_prompt_chunk_tokens: in_memory_chunk_tokens,
        streaming_prompt_chunk_tokens: 4_096,
        prefill_layer_submission_interval: 1,
        decode_layer_submission_interval: 3,
        use_gated_delta_chunkwise_nax_prefill: true,
        // Keep isolated to `qwen35-dense` until separately measured on MoE.
        use_causal_prefill_sdpa_d256_nax: false,
        use_row_exact_tree_attention: true,
        use_register_ordered_projections_for_draft_tree: false,
        use_gpu_keyed_draft_verification_sampling: true,
        use_two_tier_draft_shortlist: true,
        draft_tree_node_budget_override: None,
        candidate_verify_widths: &QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS,
        enable_early_successor_submission: false,
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod policy_tests;
