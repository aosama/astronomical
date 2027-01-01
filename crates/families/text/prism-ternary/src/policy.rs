//! Explicit per-geometry [`FamilyExecutionPolicy`] for `prism-ternary`.
//!
//! Distinguishes compact 2B (`H <= 2048`), compact 4B (`2048 < H <= 3072`), and
//! large 27B (`H = 5120, L = 64`) folded Hadamard-rotated 2-bit ternary packs.
//! All tiers enable chunkwise NAX GDN prefill, row-exact tree attention,
//! register-ordered draft-tree projections (fused with signed Hadamard rotation
//! + group sums), GPU keyed verification sampling, and two-tier shortlist scoring.

use text_generation::FamilyExecutionPolicy;

pub const PRISM_COMPACT_VERIFY_WIDTHS: [usize; 3] = [1, 4, 8];
pub const PRISM_LARGE_VERIFY_WIDTHS: [usize; 3] = [1, 8, 16];

pub const COMPACT_2B_TERNARY_MAX_HIDDEN_SIZE: usize = 2_048;
pub const COMPACT_4B_TERNARY_MAX_HIDDEN_SIZE: usize = 3_072;

/// Resolves the explicit [`FamilyExecutionPolicy`] for a folded ternary pack
/// with `hidden_size`.
#[must_use]
pub const fn resolve_prism_ternary_execution_policy(hidden_size: usize) -> FamilyExecutionPolicy {
    let (prefill_cadence, decode_cadence, verify_widths, submit_early): (
        usize,
        usize,
        &'static [usize],
        bool,
    ) = if hidden_size <= COMPACT_2B_TERNARY_MAX_HIDDEN_SIZE {
        (4, 6, &PRISM_COMPACT_VERIFY_WIDTHS, true)
    } else if hidden_size <= COMPACT_4B_TERNARY_MAX_HIDDEN_SIZE {
        (2, 4, &PRISM_COMPACT_VERIFY_WIDTHS, false)
    } else {
        // On 64-layer Ternary-Bonsai-2.5-27B (H = 5,120), submitting every 4
        // prefill layers beat per-layer submission 12/12 rounds in
        // `mlx-performance-profiler` (1,264.07 ms vs 1,276.50 ms per 512-token
        // span, cutting GPU idle synchronization wait from 20.76 ms to 5.44 ms).
        (4, 3, &PRISM_LARGE_VERIFY_WIDTHS, false)
    };
    FamilyExecutionPolicy {
        use_two_tier_draft_shortlist: true,
        use_gpu_keyed_draft_verification_sampling: true,
        use_register_ordered_projections_for_draft_tree: true,
        use_row_exact_tree_attention: true,
        // Keep isolated to `qwen35-dense` until separately measured on ternary packs.
        use_causal_prefill_sdpa_d256_nax: false,
        use_gated_delta_chunkwise_nax_prefill: true,
        draft_tree_node_budget_override: None,
        candidate_verify_widths: verify_widths,
        enable_early_successor_submission: submit_early,
        decode_layer_submission_interval: decode_cadence,
        prefill_layer_submission_interval: prefill_cadence,
        streaming_prompt_chunk_tokens: 2_048,
        in_memory_prompt_chunk_tokens: 2_048,
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod policy_tests;
