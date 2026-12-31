//! Family-agnostic `DraftPolicy` runtime helpers: headroom-capped candidate
//! verify widths, cost-profile classification, context-copy arbitration, and
//! completed-round observation (#3173).

use engine_core::speculative_decoding::draft_policy::{
    DenseBlockWidener, DraftPolicy, DraftTargetCostProfile, MAXIMUM_POLICY_VERIFY_ROWS,
};
use runtime_integration::MlxRuntime;

use super::context_copy_proposer::ContextCopyProposer;
use super::draft_tree_round::DraftTreeRoundOutcome;
use super::draft_tree_size::query_heads_per_key_value_head;
use super::engine_draft_runtime::SpeculativeDraftRuntime;

/// Discrete verify-row buckets for sparse MoE targets (prevents
/// `mlx_buffer_cache` shape churn while offering a smooth `8 -> 6 -> 4 -> 2`
/// step-down on moderate-acceptance literary prose instead of dropping straight
/// from 4 to plain decode; #3441).
pub const MOE_CANDIDATE_VERIFY_WIDTHS: [usize; 5] = [1, 2, 4, 6, 8];

/// Discrete verify-row buckets for large dense targets (`DenseBlockWidener`
/// selects 8 vs 16 rows; `1` provides automatic plain-decode fallback).
pub const DENSE_CANDIDATE_VERIFY_WIDTHS: [usize; 3] = [1, 8, 16];

/// Discrete verify-row buckets for compact dense targets (`hidden_size < 4096`,
/// e.g. 2B/4B) whose tree caps at 8 verify rows: `4` wins long-context 2B and
/// `8` wins 4B and high-acceptance 2B.
pub const COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS: [usize; 3] = [1, 4, 8];

/// Conservative transient working-set allowance per extra verify row on
/// streamed MoE targets (64 MiB), ensuring active-memory headroom caps `T`
/// before `ActiveMemoryLimitExceeded`.
pub const STREAMED_MOE_MARGINAL_BYTES_PER_ROW: u64 = 64 * 1024 * 1024;

/// Conservative activation and `astro_decoder_state_cache` workspace allowance
/// per extra verify row on resident models (12 MiB; measured peak added
/// `mlx_working_buffers` on resident Qwen4-35B-A3B is 7.65 MiB/extra-row at
/// `T = 6` and 9.08 MiB/extra-row at `T = 8`, preserving >30% headroom).
pub const RESIDENT_MARGINAL_BYTES_PER_ROW: u64 = 12 * 1024 * 1024;

/// Selects the target's `DraftTargetCostProfile` from expert count and live
/// residency.
#[must_use]
pub const fn target_cost_profile(
    expert_count: u32,
    is_streamed_moe: bool,
) -> DraftTargetCostProfile {
    if expert_count == 0 {
        DraftTargetCostProfile::Dense
    } else if is_streamed_moe {
        DraftTargetCostProfile::SparseMoeStreamed
    } else {
        DraftTargetCostProfile::SparseMoeResident
    }
}

/// Computes the maximum verify rows `DraftPolicy` may schedule for a target.
#[must_use]
pub fn max_verify_rows_for_target(
    draft_tree_node_budget: Option<usize>,
    expert_count: u32,
) -> usize {
    if let Some(node_budget) = draft_tree_node_budget {
        return (node_budget + 1).clamp(1, MAXIMUM_POLICY_VERIFY_ROWS);
    }
    if expert_count > 0 {
        8
    } else {
        MAXIMUM_POLICY_VERIFY_ROWS
    }
}

/// Discrete candidate verify widths for a target (`&[1, 2, 4, 6, 8]` for MoE,
/// `&[1, 4, 8]` for compact dense targets capped at 8 rows, `&[1, 8, 16]` for
/// larger dense targets).
#[must_use]
pub fn candidate_verify_widths(expert_count: u32, max_verify_rows: usize) -> &'static [usize] {
    if expert_count > 0 {
        &MOE_CANDIDATE_VERIFY_WIDTHS
    } else if max_verify_rows <= 8 {
        &COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS
    } else {
        &DENSE_CANDIDATE_VERIFY_WIDTHS
    }
}

/// Returns `(available_headroom_bytes, marginal_bytes_per_extra_row)` derived
/// from `runtime`'s active memory limit and current MLX memory snapshot.
#[must_use]
pub fn available_speculative_headroom_bytes(
    runtime: &MlxRuntime,
    is_streamed_moe: bool,
) -> (u64, u64) {
    let active_limit_bytes =
        u64::try_from(runtime.memory_limits().active_memory_limit_bytes()).unwrap_or(0);
    if active_limit_bytes == 0 {
        return (u64::MAX, 0);
    }
    let Ok(snapshot) = runtime.memory_snapshot() else {
        // Fail conservative when memory telemetry is unreadable so speculative
        // width caps to plain decode rather than exceeding the active limit.
        return (0, STREAMED_MOE_MARGINAL_BYTES_PER_ROW);
    };
    let current_active_bytes = u64::try_from(snapshot.active_memory_bytes()).unwrap_or(u64::MAX);
    let available_headroom_bytes = active_limit_bytes.saturating_sub(current_active_bytes);
    let marginal_bytes_per_row = if is_streamed_moe {
        STREAMED_MOE_MARGINAL_BYTES_PER_ROW
    } else {
        RESIDENT_MARGINAL_BYTES_PER_ROW
    };
    (available_headroom_bytes, marginal_bytes_per_row)
}

/// Maximum linear copied nodes that still fit the row-exact tree attention
/// kernel tile budget (`row_count * query_group <= 128`, capped at 16 rows).
#[must_use]
pub fn maximum_copied_nodes_for_query_group(
    query_head_count: u32,
    key_value_head_count: u32,
) -> usize {
    let query_group =
        query_heads_per_key_value_head(query_head_count, key_value_head_count).max(1) as usize;
    let maximum_rows = (128 / query_group).min(16);
    maximum_rows.saturating_sub(1)
}

/// Upper bound on verify rows planned for one draft-tree or context-copy round,
/// capped by both the drafter/dense-widener budget and `DraftPolicy` headroom.
#[derive(Debug, Clone, Copy)]
pub struct RoundPlanningRequest<'a> {
    pub policy: Option<&'a DraftPolicy>,
    pub draft_runtime: &'a SpeculativeDraftRuntime,
    pub used_copied_chain: bool,
    pub copied_len: usize,
    pub dense_block_row_limit: Option<usize>,
    pub available_headroom_bytes: u64,
    pub marginal_bytes_per_extra_row: u64,
}

#[must_use]
pub fn planned_verify_rows(request: &RoundPlanningRequest<'_>) -> usize {
    let base_rows = if request.used_copied_chain {
        request.copied_len + 1
    } else {
        let budget_rows = request.draft_runtime.tree_options.node_budget + 1;
        request
            .dense_block_row_limit
            .map_or(budget_rows, |limit| budget_rows.min(limit))
    };
    let policy_cap = request.policy.map_or(base_rows, |active_policy| {
        let headroom_cap = if request.used_copied_chain {
            DraftPolicy::headroom_capped_copy_rows
        } else {
            DraftPolicy::headroom_capped_max_rows
        };
        headroom_cap(
            active_policy,
            request.available_headroom_bytes,
            request.marginal_bytes_per_extra_row,
        )
    });
    base_rows.min(policy_cap).max(1)
}

/// Parameters controlling a headroom-capped `context_copy` proposal.
#[derive(Debug, Clone, Copy)]
pub struct HeadroomCopyProposalRequest {
    pub request_copy_limit: usize,
    pub available_headroom_bytes: u64,
    pub marginal_bytes_per_extra_row: u64,
    pub for_dflash_skip: bool,
}

/// Proposes a headroom-capped `context_copy` chain arbitrated against
/// `policy`'s calibrated neural throughput rate, returning both the proposed
/// token chain and the matched context length for outcome grading.
pub fn propose_headroom_capped_copy(
    policy: Option<&DraftPolicy>,
    context_copy: &mut ContextCopyProposer,
    request: HeadroomCopyProposalRequest,
) -> (Vec<u32>, Option<usize>) {
    let copied_chain = match policy {
        Some(active_policy) => {
            let headroom_copy_cap = active_policy
                .headroom_capped_copy_rows(
                    request.available_headroom_bytes,
                    request.marginal_bytes_per_extra_row,
                )
                .saturating_sub(1);
            let copy_limit = request.request_copy_limit.min(headroom_copy_cap);
            let neural_rate = active_policy.smoothed_neural_rate_tok_per_ms();
            if request.for_dflash_skip {
                context_copy.propose_for_dflash_skip_with_policy(
                    copy_limit,
                    active_policy,
                    neural_rate,
                )
            } else {
                context_copy.propose_with_policy(copy_limit, active_policy, neural_rate)
            }
        }
        None if request.for_dflash_skip => {
            context_copy.propose_for_dflash_skip(request.request_copy_limit)
        }
        None => context_copy.propose(request.request_copy_limit),
    };
    let copy_match_length = context_copy.take_last_standalone_match_length();
    (copied_chain, copy_match_length)
}

/// Verification counts and elapsed latency for one context-copy round.
#[derive(Debug, Clone, Copy)]
pub struct ContextCopyRoundMetrics {
    pub copy_match_length: Option<usize>,
    pub drafted_token_count: usize,
    pub accepted_token_count: usize,
    pub verified_row_count: usize,
    pub round_elapsed_ms: f64,
}

/// Records one completed context-copy verification round into both the
/// proposer's rolling hit rate and `DraftPolicy`'s match-length bucket table
/// without mixing verify-only copy timings into the neural latency table.
pub fn observe_context_copy_round(
    policy: Option<&mut DraftPolicy>,
    context_copy: &mut ContextCopyProposer,
    metrics: ContextCopyRoundMetrics,
) {
    context_copy.observe_round(metrics.accepted_token_count, metrics.drafted_token_count);
    if let Some(active_policy) = policy {
        if let Some(match_length) = metrics.copy_match_length {
            active_policy.observe_context_copy(
                match_length,
                metrics.drafted_token_count,
                metrics.accepted_token_count,
            );
        }
        active_policy
            .observe_context_copy_latency(metrics.verified_row_count, metrics.round_elapsed_ms);
    }
}

/// Completed draft-tree or context-copy round observation passed to `DraftPolicy`.
#[derive(Debug, Clone, Copy)]
pub struct CompletedDraftRoundObservation<'round> {
    pub expert_count: u32,
    pub round_outcome: &'round DraftTreeRoundOutcome,
    pub round_elapsed_ms: f64,
    pub used_copied_chain: bool,
    pub copy_match_length: Option<usize>,
}

/// Feeds one completed draft-tree or context-copy round into `DraftPolicy` and
/// `DenseBlockWidener`, returning the refined baseline step duration (in ms)
/// when available.
pub fn observe_completed_draft_tree_round(
    policy: Option<&mut DraftPolicy>,
    context_copy: &mut ContextCopyProposer,
    dense_block_widener: &mut DenseBlockWidener,
    observation: CompletedDraftRoundObservation<'_>,
) -> Option<f64> {
    let round_outcome = observation.round_outcome;
    if observation.used_copied_chain {
        observe_context_copy_round(
            policy,
            context_copy,
            ContextCopyRoundMetrics {
                copy_match_length: observation.copy_match_length,
                drafted_token_count: round_outcome.drafted_token_count,
                accepted_token_count: round_outcome.accepted_proposal_count,
                verified_row_count: round_outcome.verified_row_count,
                round_elapsed_ms: observation.round_elapsed_ms,
            },
        );
        return None;
    }
    if observation.expert_count == 0 {
        let kept_rows = round_outcome.accepted_proposal_count + 1;
        dense_block_widener.observe_round(kept_rows, round_outcome.verified_row_count);
    }
    let active_policy = policy?;
    if round_outcome.verified_row_count <= 1 {
        // Exclude drafter latency from the T=1 plain decode scale.
        let verify_only_ms = round_outcome.stages.verify.elapsed.as_secs_f64() * 1_000.0;
        active_policy.observe_latency(1, verify_only_ms);
    } else {
        let draft_elapsed_ms = round_outcome.stages.draft.elapsed.as_secs_f64() * 1_000.0;
        active_policy.observe_neural_draft_latency(draft_elapsed_ms);
        active_policy.observe_round(
            round_outcome.verified_row_count,
            observation.round_elapsed_ms,
            &round_outcome.step_confidences,
            round_outcome.accepted_proposal_count,
        );
    }
    active_policy.baseline_step_ms()
}

#[cfg(test)]
#[path = "draft_policy_runtime_tests.rs"]
mod tests;
