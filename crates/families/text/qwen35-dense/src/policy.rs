//! Explicit per-geometry [`FamilyExecutionPolicy`] for `qwen35-dense`.
//!
//! Small dense models (`H <= 1536`, e.g. `Qwen3.5-0.8B` `H=1024, L=24`) have
//! tiny per-layer activations and benefit from wider 4-layer prefill / 6-layer
//! decode submission groups plus early successor submission before host readback.
//! Large dense models (`Qwen3.8-27B` `H=5120, L=64`) evaluate after every
//! multi-token prefill layer so 64 layers never stack `mlx_working_buffers`,
//! submit every 3 layers during decode/verify, and widen verify candidates up
//! to 16 rows (`&[1, 8, 16]`).

use text_generation::FamilyExecutionPolicy;

/// Discrete verify widths for compact dense models (`H < 4096`).
pub const QWEN35_DENSE_COMPACT_VERIFY_WIDTHS: [usize; 3] = [1, 4, 8];
/// Discrete verify widths for large dense models (`H >= 4096`, e.g. `27B`).
pub const QWEN35_DENSE_LARGE_VERIFY_WIDTHS: [usize; 3] = [1, 8, 16];

pub const SMALL_DENSE_MAX_HIDDEN_SIZE: usize = 1_536;
pub const COMPACT_DENSE_MAX_HIDDEN_SIZE: usize = 4_096;

const SMALL_DENSE_POLICY: FamilyExecutionPolicy = FamilyExecutionPolicy {
    in_memory_prompt_chunk_tokens: 2_048,
    streaming_prompt_chunk_tokens: 2_048,
    // 12-round profiler race on Qwen3.5-0.8B (H=1024, L=24, T=2048): 4-layer
    // prefill submission beat 1-layer 12/12 rounds (120.6 ms vs 124.4 ms, cutting
    // host-GPU idle 5.85 -> 1.63 ms while keeping working buffers 1/6-model bounded).
    prefill_layer_submission_interval: 4,
    // 12-round profiler race on Qwen3.5-0.8B (8 reply tokens/round): 3-layer
    // decode submission beat single-graph (0) 12/12 rounds (+9.6%) and edged
    // 6-layer submission 11/12 rounds (23.87 ms vs 24.41 ms).
    decode_layer_submission_interval: 3,
    enable_early_successor_submission: true,
    candidate_verify_widths: &QWEN35_DENSE_COMPACT_VERIFY_WIDTHS,
    draft_tree_node_budget_override: None,
    use_gated_delta_chunkwise_nax_prefill: true,
    // 12-round profiler races across 2K–100K on M5 Pro (24Q/4KV, D=256):
    // `astro_primitive_causal_prefill_sdpa_d256_nax` (`4 KiB` SRAM, `WM=2`,
    // `GQA_IN_TG`) beat MLX `steel_attention_dsplit` 10–12/12 rounds
    // (-10.5% to -18.5% wall) while matching or beating MLX vs FP32 reference.
    // Load-time probe fails closed on pre-M5 GPUs.
    use_causal_prefill_sdpa_d256_nax: true,
    use_row_exact_tree_attention: true,
    use_register_ordered_projections_for_draft_tree: true,
    use_gpu_keyed_draft_verification_sampling: true,
    use_two_tier_draft_shortlist: true,
};

/// Resolves the explicit [`FamilyExecutionPolicy`] for a native dense Qwen 3.5
/// checkpoint with `hidden_size`.
#[must_use]
pub const fn resolve_qwen35_dense_execution_policy(hidden_size: usize) -> FamilyExecutionPolicy {
    if hidden_size <= SMALL_DENSE_MAX_HIDDEN_SIZE {
        return SMALL_DENSE_POLICY;
    }
    let widths: &'static [usize] = if hidden_size < COMPACT_DENSE_MAX_HIDDEN_SIZE {
        &QWEN35_DENSE_COMPACT_VERIFY_WIDTHS
    } else {
        &QWEN35_DENSE_LARGE_VERIFY_WIDTHS
    };
    FamilyExecutionPolicy {
        candidate_verify_widths: widths,
        prefill_layer_submission_interval: 1,
        decode_layer_submission_interval: 3,
        enable_early_successor_submission: false,
        ..SMALL_DENSE_POLICY
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod policy_tests;
