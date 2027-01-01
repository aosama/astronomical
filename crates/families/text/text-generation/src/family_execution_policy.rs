//! Explicit per-family execution tuning policy.
//!
//! Every family crate constructs [`FamilyExecutionPolicy`] explicitly in its
//! own `policy.rs`. Omitting `Default` forces each family to decide every
//! prompt chunk size, layer submission interval, and speculative verification
//! primitive rather than silently inheriting an unmeasured fallback.

use ipc_protocol::{PromptProcessingChunkReason, PromptProcessingChunkReport};

/// The GPU generation a model loads on, as far as prompt-chunk and matrix-unit
/// policy selection cares.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PromptChunkGpu {
    /// Apple M5 or newer (Metal 4 tensor / NAX matrix units).
    M5OrNewer,
    /// Pre-M5 Apple GPU, or a GPU whose architecture name could not be queried.
    OlderThanM5,
    /// Build without Metal where MLX runs on the CPU.
    CpuOnly,
}

/// Explicit tuning parameters owned by a text model family.
///
/// Deliberately implements no `Default` trait so adding a new tuning knob
/// requires an explicit decision in every family's `policy.rs`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FamilyExecutionPolicy {
    pub in_memory_prompt_chunk_tokens: usize,
    pub streaming_prompt_chunk_tokens: usize,
    pub prefill_layer_submission_interval: usize,
    pub decode_layer_submission_interval: usize,
    pub use_gated_delta_chunkwise_nax_prefill: bool,
    pub use_causal_prefill_sdpa_d256_nax: bool,
    pub use_row_exact_tree_attention: bool,
    pub use_register_ordered_projections_for_draft_tree: bool,
    pub use_gpu_keyed_draft_verification_sampling: bool,
    pub use_two_tier_draft_shortlist: bool,
    pub draft_tree_node_budget_override: Option<usize>,
    pub candidate_verify_widths: &'static [usize],
    pub enable_early_successor_submission: bool,
}

/// Resolved prompt-processing chunk size and its status report for one load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SettledPolicyPromptChunk {
    pub chunk_tokens: u32,
    pub report: PromptProcessingChunkReport,
}

/// Settles the active prompt-processing chunk size from an optional operator
/// override or the family's explicit [`FamilyExecutionPolicy`].
#[must_use]
pub fn settle_policy_prompt_chunk(
    configured_chunk_tokens: Option<u32>,
    policy: FamilyExecutionPolicy,
    holds_whole_model: bool,
    has_routed_experts: bool,
    gpu: PromptChunkGpu,
) -> SettledPolicyPromptChunk {
    if !holds_whole_model {
        let streaming_tokens =
            u32::try_from(policy.streaming_prompt_chunk_tokens.max(1)).unwrap_or(u32::MAX);
        return SettledPolicyPromptChunk {
            chunk_tokens: streaming_tokens,
            report: PromptProcessingChunkReport {
                chunk_tokens: streaming_tokens,
                reason: PromptProcessingChunkReason::SsdStreaming,
            },
        };
    }
    if let Some(configured_tokens) = configured_chunk_tokens {
        let bounded_tokens = configured_tokens.max(1);
        return SettledPolicyPromptChunk {
            chunk_tokens: bounded_tokens,
            report: PromptProcessingChunkReport {
                chunk_tokens: bounded_tokens,
                reason: PromptProcessingChunkReason::Configured,
            },
        };
    }
    let policy_in_memory_tokens =
        u32::try_from(policy.in_memory_prompt_chunk_tokens.max(1)).unwrap_or(u32::MAX);
    let reason = match (gpu, has_routed_experts) {
        (PromptChunkGpu::CpuOnly, _) => PromptProcessingChunkReason::CpuBuild,
        (_, false) => PromptProcessingChunkReason::ModelWithoutExperts,
        (PromptChunkGpu::M5OrNewer, true) => PromptProcessingChunkReason::ExpertModelOnM5OrNewer,
        (PromptChunkGpu::OlderThanM5, true) => PromptProcessingChunkReason::GpuOlderThanM5,
    };
    SettledPolicyPromptChunk {
        chunk_tokens: policy_in_memory_tokens,
        report: PromptProcessingChunkReport {
            chunk_tokens: policy_in_memory_tokens,
            reason,
        },
    }
}

/// Detects the active Apple GPU generation for prompt-chunk and kernel policy
/// selection.
#[cfg(all(feature = "direct-mlx", target_os = "macos"))]
#[must_use]
pub fn detect_prompt_chunk_gpu() -> PromptChunkGpu {
    let arch = match runtime_integration::gpu_architecture_name() {
        Ok(name) => name,
        Err(err) => {
            tracing::warn!(%err, "failed to read Apple GPU architecture; assuming pre-M5");
            return PromptChunkGpu::OlderThanM5;
        }
    };
    if runtime_integration::is_m5_or_newer_gpu(&arch) {
        PromptChunkGpu::M5OrNewer
    } else {
        PromptChunkGpu::OlderThanM5
    }
}

/// Non-macOS or non-MLX builds execute without Apple Metal matrix units.
#[cfg(not(all(feature = "direct-mlx", target_os = "macos")))]
#[must_use]
pub const fn detect_prompt_chunk_gpu() -> PromptChunkGpu {
    PromptChunkGpu::CpuOnly
}

#[cfg(test)]
#[path = "family_execution_policy_tests.rs"]
mod family_execution_policy_tests;
