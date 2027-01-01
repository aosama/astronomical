//! Explicit per-subfamily execution tuning policy for `qwen4-hybrid`.
//!
//! `Qwen4Moe` (`35B-A3B`: `256` experts, `top_k = 8`, `H = 2,048`) and
//! `Qwen4Exp` (`Flash-Next`: `512` experts, `top_k = 10`, `H = 2,560`) have
//! fundamentally different memory footprints, N-gram table pressure, Dual
//! ANE+GPU prefill hardware contracts, and verify-row buffer ceilings.
//!
//! [`Qwen4SubfamilyExecutionPolicy`] deliberately omits `Default` and builds
//! each subfamily from an independent constructor without struct-update syntax
//! so tuning one subfamily never silently alters the other.

use std::sync::OnceLock;

use engine_core::speculative_decoding::draft_policy::MAXIMUM_POLICY_VERIFY_ROWS;
use text_generation::PromptChunkGpu;

use crate::qwen3_5_core::configuration::{Qwen3_5Config, Qwen4ArchitectureVariant};

/// Discrete verify-row buckets for `Qwen4Moe` (`256` experts, `H = 2,048`).
pub const QWEN4_MOE_CANDIDATE_VERIFY_WIDTHS: [usize; 5] = [1, 2, 4, 6, 8];

/// Discrete verify-row buckets for `Qwen4Exp` (`Flash-Next`: `512` experts,
/// `H = 2,560`). Capped at `4` rows unless a hosted `DFlash2` drafter
/// explicitly overrides the tree budget so `Flash-Next` never allocates 6-row
/// or 8-row `mlx_working_buffers` for MTP or context-copy verification.
pub const QWEN4_EXP_CANDIDATE_VERIFY_WIDTHS: [usize; 3] = [1, 2, 4];

/// Discrete verify-row buckets for legacy single-lane `qwen3_5_moe` checkpoints.
pub const LEGACY_QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS: [usize; 5] = [1, 2, 4, 6, 8];

/// Discrete verify-row buckets for compact legacy dense checkpoints (`H < 4,096`).
pub const LEGACY_COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS: [usize; 3] = [1, 4, 8];

/// Discrete verify-row buckets for wide legacy dense checkpoints (`H >= 4,096`).
pub const LEGACY_DENSE_CANDIDATE_VERIFY_WIDTHS: [usize; 3] = [1, 8, 16];

/// Architecture subfamily served by `qwen4-hybrid`.
///
/// Intentionally omits `Default` so callers classify checkpoints explicitly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4SubfamilyKind {
    /// 4-lane `qwen4_moe` (e.g., `Qwen4-35B-A3B`: `256` experts, `top_k = 8`, `H = 2,048`).
    Qwen4Moe,
    /// 4-lane `qwen4_exp` (e.g., `Qwen3.8-Flash-Next`: `512` experts, `top_k = 10`, `H = 2,560`).
    Qwen4Exp,
    /// Legacy single-lane `qwen3_5` / `qwen3_5_moe` checkpoint parsed via `Qwen3_5Config`.
    LegacySingleLaneQwen35,
}

/// Explicit, non-co-dependent execution policy for a `qwen4-hybrid` subfamily.
///
/// Intentionally implements no `Default` trait: adding any new execution or
/// memory-governance knob requires an explicit per-subfamily decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen4SubfamilyExecutionPolicy {
    pub subfamily: Qwen4SubfamilyKind,
    pub in_memory_prompt_chunk_tokens: u32,
    pub streaming_prompt_chunk_tokens: u32,
    pub prefill_layer_submission_interval: usize,
    pub reply_submission_layer_interval: usize,
    pub tree_async_submission_layer_interval: usize,
    pub candidate_verify_widths: &'static [usize],
    pub allow_neural_engine_prefill_overlap: bool,
    pub allow_resident_dflash_branching_tree: bool,
    pub ngram_always_bypass_macos_file_cache: bool,
}

impl Qwen4SubfamilyExecutionPolicy {
    /// Whether hosted `DFlash2` speculation should widen from a linear causal
    /// chain (`children_per_node = 1`) to a compact 7-node branching tree
    /// (`children_per_node = 3`, collapsing near-single-path rounds) (#3778).
    ///
    /// Enabled only on `Qwen4Moe` when all 40 expert layers fit in RAM so
    /// branching siblings never trigger SSD `astro_expert_cache` page misses.
    #[must_use]
    pub const fn should_use_dflash_branching_tree(
        &self,
        every_expert_layer_resident: bool,
    ) -> bool {
        self.allow_resident_dflash_branching_tree && every_expert_layer_resident
    }

    /// Whether Layer-1 PLE N-gram shard reads should enable `F_NOCACHE` to
    /// bypass `macos_file_cache`.
    #[must_use]
    pub const fn should_bypass_ngram_macos_file_cache(
        &self,
        every_expert_layer_resident: bool,
    ) -> bool {
        self.ngram_always_bypass_macos_file_cache || !every_expert_layer_resident
    }

    /// Maximum verify rows `DraftPolicy` may schedule when paired with an
    /// optional hosted `DFlash2` drafter (`hosted_dflash_node_budget`).
    #[must_use]
    pub fn max_verify_rows(&self, hosted_dflash_node_budget: Option<usize>) -> usize {
        if let Some(node_budget) = hosted_dflash_node_budget {
            return node_budget
                .saturating_add(1)
                .clamp(1, MAXIMUM_POLICY_VERIFY_ROWS);
        }
        self.policy_verify_row_ceiling()
    }

    /// Candidate verify widths offered to `DraftPolicy`, respecting
    /// `self.candidate_verify_widths` unless a hosted `DFlash2` drafter
    /// explicitly overrides the tree budget.
    #[must_use]
    pub fn candidate_verify_widths_for_drafter(
        &self,
        expert_count: u32,
        hosted_dflash_node_budget: Option<usize>,
    ) -> &'static [usize] {
        let Some(node_budget) = hosted_dflash_node_budget else {
            return self.candidate_verify_widths;
        };
        let hosted_max_rows = self.max_verify_rows(Some(node_budget));
        if hosted_max_rows > self.policy_verify_row_ceiling() {
            return fallback_candidate_verify_widths_for_override(expert_count, hosted_max_rows);
        }
        let matching_prefix_length = self
            .candidate_verify_widths
            .iter()
            .take_while(|&&width| width <= hosted_max_rows)
            .count();
        if matching_prefix_length == 0 {
            &self.candidate_verify_widths[..1]
        } else {
            &self.candidate_verify_widths[..matching_prefix_length]
        }
    }

    const fn policy_verify_row_ceiling(&self) -> usize {
        match self.candidate_verify_widths.last() {
            Some(&last_width) if last_width > MAXIMUM_POLICY_VERIFY_ROWS => {
                MAXIMUM_POLICY_VERIFY_ROWS
            }
            Some(&last_width) if last_width >= 1 => last_width,
            _ => 1,
        }
    }
}

/// Classifies `config` into its explicit [`Qwen4SubfamilyKind`].
#[must_use]
pub const fn classify_qwen4_subfamily(config: &Qwen3_5Config) -> Qwen4SubfamilyKind {
    match config.qwen4_exp_architecture() {
        Some(architecture) => match architecture.variant {
            Qwen4ArchitectureVariant::Qwen4Moe => Qwen4SubfamilyKind::Qwen4Moe,
            Qwen4ArchitectureVariant::FlashNext => Qwen4SubfamilyKind::Qwen4Exp,
        },
        None => Qwen4SubfamilyKind::LegacySingleLaneQwen35,
    }
}

/// Resolves the explicit [`Qwen4SubfamilyExecutionPolicy`] for `config` on `gpu`.
#[must_use]
pub const fn resolve_qwen4_hybrid_execution_policy(
    config: &Qwen3_5Config,
    gpu: PromptChunkGpu,
) -> Qwen4SubfamilyExecutionPolicy {
    match classify_qwen4_subfamily(config) {
        Qwen4SubfamilyKind::Qwen4Moe => resolve_qwen4_moe_execution_policy(gpu),
        Qwen4SubfamilyKind::Qwen4Exp => resolve_qwen4_exp_execution_policy(gpu),
        Qwen4SubfamilyKind::LegacySingleLaneQwen35 => {
            resolve_legacy_single_lane_qwen35_execution_policy(config, gpu)
        }
    }
}

/// Memoizes host Apple GPU generation detection once per worker process so
/// per-step decode and `macos_file_cache` synchronization callers never repeat
/// MLX-C device-info FFI queries or string allocations.
#[must_use]
pub fn detected_host_prompt_chunk_gpu() -> PromptChunkGpu {
    static HOST_PROMPT_CHUNK_GPU: OnceLock<PromptChunkGpu> = OnceLock::new();
    *HOST_PROMPT_CHUNK_GPU
        .get_or_init(text_generation::family_execution_policy::detect_prompt_chunk_gpu)
}

const fn resolve_qwen4_moe_execution_policy(gpu: PromptChunkGpu) -> Qwen4SubfamilyExecutionPolicy {
    let in_memory_prompt_chunk_tokens = match gpu {
        PromptChunkGpu::M5OrNewer => 4_096,
        PromptChunkGpu::OlderThanM5 | PromptChunkGpu::CpuOnly => 2_048,
    };
    Qwen4SubfamilyExecutionPolicy {
        subfamily: Qwen4SubfamilyKind::Qwen4Moe,
        in_memory_prompt_chunk_tokens,
        streaming_prompt_chunk_tokens: 4_096,
        prefill_layer_submission_interval: 1,
        reply_submission_layer_interval: 8,
        tree_async_submission_layer_interval: 4,
        candidate_verify_widths: &QWEN4_MOE_CANDIDATE_VERIFY_WIDTHS,
        allow_neural_engine_prefill_overlap: true,
        // M5 Pro 12-round profiler + T=1.0 A-B-A (#3778): 8-row branching verify
        // matches linear within 0.15-0.33 ms (27.42->27.57 ms at 512 tok;
        // 29.00->29.33 ms at 2,500 tok via `sparse_block_sdpa_tree`), lifting
        // warm T=1.0 decode +5.0% short (168.8->177.3 tok/s) and +13.2-22.8%
        // past 2,048 tokens (137.5->155.6-168.4 tok/s; served 123.4->141.6 /
        // 110.7->119.2 tok/s).
        allow_resident_dflash_branching_tree: true,
        // Resident 35B-A3B `-ngram` checkpoints fit all 40 expert layers in RAM
        // and reuse warm `macos_file_cache` pages, switching to `F_NOCACHE`
        // only when `astro_expert_cache` streams under memory pressure.
        ngram_always_bypass_macos_file_cache: false,
    }
}

const fn resolve_qwen4_exp_execution_policy(gpu: PromptChunkGpu) -> Qwen4SubfamilyExecutionPolicy {
    let in_memory_prompt_chunk_tokens = match gpu {
        PromptChunkGpu::M5OrNewer => 4_096,
        PromptChunkGpu::OlderThanM5 | PromptChunkGpu::CpuOnly => 2_048,
    };
    Qwen4SubfamilyExecutionPolicy {
        subfamily: Qwen4SubfamilyKind::Qwen4Exp,
        in_memory_prompt_chunk_tokens,
        streaming_prompt_chunk_tokens: 4_096,
        prefill_layer_submission_interval: 1,
        reply_submission_layer_interval: 8,
        tree_async_submission_layer_interval: 4,
        candidate_verify_widths: &QWEN4_EXP_CANDIDATE_VERIFY_WIDTHS,
        allow_neural_engine_prefill_overlap: false,
        allow_resident_dflash_branching_tree: false,
        // Flash-Next's ~30 GB N-gram table sits beside a ~113 GB 512-expert
        // model: scattered N-gram reads must always set `F_NOCACHE` so
        // `macos_file_cache` growth never evicts unified memory pages.
        ngram_always_bypass_macos_file_cache: true,
    }
}

const fn resolve_legacy_single_lane_qwen35_execution_policy(
    config: &Qwen3_5Config,
    gpu: PromptChunkGpu,
) -> Qwen4SubfamilyExecutionPolicy {
    let has_routed_experts = config.expert_count() > 0;
    let in_memory_prompt_chunk_tokens = match (gpu, has_routed_experts) {
        (PromptChunkGpu::M5OrNewer, true) => 4_096,
        _ => 2_048,
    };
    let candidate_verify_widths: &'static [usize] = if has_routed_experts {
        &LEGACY_QWEN35_MOE_CANDIDATE_VERIFY_WIDTHS
    } else if config.hidden_size() < 4_096 {
        &LEGACY_COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS
    } else {
        &LEGACY_DENSE_CANDIDATE_VERIFY_WIDTHS
    };
    Qwen4SubfamilyExecutionPolicy {
        subfamily: Qwen4SubfamilyKind::LegacySingleLaneQwen35,
        in_memory_prompt_chunk_tokens,
        streaming_prompt_chunk_tokens: 4_096,
        prefill_layer_submission_interval: 1,
        reply_submission_layer_interval: 8,
        tree_async_submission_layer_interval: 4,
        candidate_verify_widths,
        allow_neural_engine_prefill_overlap: false,
        allow_resident_dflash_branching_tree: false,
        ngram_always_bypass_macos_file_cache: false,
    }
}

const fn fallback_candidate_verify_widths_for_override(
    expert_count: u32,
    hosted_max_rows: usize,
) -> &'static [usize] {
    if expert_count > 0 {
        &QWEN4_MOE_CANDIDATE_VERIFY_WIDTHS
    } else if hosted_max_rows <= 8 {
        &LEGACY_COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS
    } else {
        &LEGACY_DENSE_CANDIDATE_VERIFY_WIDTHS
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod policy_tests;
