//! Model-level wiring for `DraftPolicy`, headroom-capped candidate verify
//! widths, load-time `T = 1` warmup seeding, and sequential logit constraint
//! snapshots (#3173).

use std::time::{Duration, Instant};

use engine_core::speculative_decoding::draft_policy::{
    DenseBlockWidener, DraftPolicy, DraftTargetCostProfile, MAXIMUM_POLICY_VERIFY_ROWS,
};
use text_generation::RequestDecoderStateStack;

use crate::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_core::draft_tree_decode::draft_tree_round::DraftTreeRoundOutcome;
use crate::qwen3_5_core::draft_tree_decode::draft_tree_size::query_heads_per_key_value_head;
use crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use crate::qwen3_5_core::draft_tree_decode::sequential_constrained_verification::SequentialLogitConstraints;
use crate::qwen3_5_text::model::Qwen3_5Model;

use crate::qwen3_5_text::inference_execution::context_copy_proposer::ContextCopyProposer;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;

/// Discrete verify-row buckets for sparse MoE targets (prevents
/// `mlx_buffer_cache` shape churn while offering a smooth `8 -> 6 -> 4 -> 2`
/// step-down on moderate-acceptance literary prose instead of dropping straight
/// from 4 to plain decode; #3441).
const MOE_CANDIDATE_VERIFY_WIDTHS: [usize; 5] = [1, 2, 4, 6, 8];

/// Discrete verify-row buckets for large dense targets (`DenseBlockWidener`
/// selects 8 vs 16 rows; `1` provides automatic plain-decode fallback).
const DENSE_CANDIDATE_VERIFY_WIDTHS: [usize; 3] = [1, 8, 16];

/// Discrete verify-row buckets for compact dense targets (`hidden_size < 4096`,
/// e.g. 2B/4B) whose tree caps at 8 verify rows: `4` wins long-context 2B and
/// `8` wins 4B and high-acceptance 2B.
const COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS: [usize; 3] = [1, 4, 8];

/// Conservative transient working-set allowance per extra verify row on
/// streamed MoE targets (64 MiB), ensuring active-memory headroom caps `T`
/// before `ActiveMemoryLimitExceeded`.
const STREAMED_MOE_MARGINAL_BYTES_PER_ROW: u64 = 64 * 1024 * 1024;

/// Conservative activation and `astro_decoder_state_cache` workspace allowance
/// per extra verify row on resident models (12 MiB; measured peak added
/// `mlx_working_buffers` on resident Qwen4-35B-A3B is 7.65 MiB/extra-row at
/// `T = 6` and 9.08 MiB/extra-row at `T = 8`, preserving >30% headroom).
const RESIDENT_MARGINAL_BYTES_PER_ROW: u64 = 12 * 1024 * 1024;

/// Ensures `model.reply_measurement.draft_policy` is initialized for `model`'s
/// architecture and residency profile, syncing any recorded `T = 1` baseline.
pub(in crate::qwen3_5_text::inference_execution) fn ensure_model_draft_policy(
    model: &Qwen3_5Model,
) {
    let profile = target_cost_profile_for_model(model);
    let mut policy_slot = model.reply_measurement.draft_policy.borrow_mut();
    let policy = policy_slot.get_or_insert_with(|| {
        let max_verify_rows = max_verify_rows_for_model(model);
        DraftPolicy::new(profile, max_verify_rows)
    });
    policy.update_profile_if_changed(profile);
    // Only seed `global_scale_ms` before the policy has anchored from its
    // first round. Overwriting an already-anchored scale with a single noisy
    // `draft_round_payoff` T=1 sample (which includes cold PLE reads / exiting
    // drafting) inflates `s` above steady-state `T=1`, crushing `b(6)`/`b(8)`
    // below `b(4)` and locking resident MoE onto `T=8` at temperature 0.7.
    if !policy.has_baseline_seed()
        && let Some(plain_ms) = model
            .reply_measurement
            .draft_round_costs
            .plain_token_milliseconds()
    {
        policy.seed_baseline_step_ms(plain_ms);
    }
}

/// Discrete candidate verify widths for `model` (`&[1, 2, 4, 6, 8]` for MoE,
/// `&[1, 4, 8]` for compact dense targets capped at 8 rows, `&[1, 8, 16]` for
/// larger dense targets).
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn candidate_verify_widths_for_model(
    model: &Qwen3_5Model,
) -> &'static [usize] {
    if model.config.expert_count() > 0 {
        &MOE_CANDIDATE_VERIFY_WIDTHS
    } else if max_verify_rows_for_model(model) <= 8 {
        &COMPACT_DENSE_CANDIDATE_VERIFY_WIDTHS
    } else {
        &DENSE_CANDIDATE_VERIFY_WIDTHS
    }
}

/// Returns `(available_headroom_bytes, marginal_bytes_per_extra_row)` derived
/// from `model`'s active memory limit and current MLX memory snapshot.
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn available_speculative_headroom_bytes(
    model: &Qwen3_5Model,
) -> (u64, u64) {
    let active_limit_bytes =
        u64::try_from(model.runtime().memory_limits().active_memory_limit_bytes()).unwrap_or(0);
    if active_limit_bytes == 0 {
        return (u64::MAX, 0);
    }
    let Ok(snapshot) = model.runtime().memory_snapshot() else {
        // Fail conservative when memory telemetry is unreadable so speculative
        // width caps to plain decode rather than exceeding the active limit.
        return (0, STREAMED_MOE_MARGINAL_BYTES_PER_ROW);
    };
    let current_active_bytes = u64::try_from(snapshot.active_memory_bytes()).unwrap_or(u64::MAX);
    let available_headroom_bytes = active_limit_bytes.saturating_sub(current_active_bytes);
    let marginal_bytes_per_row = if is_streamed_moe(model) {
        STREAMED_MOE_MARGINAL_BYTES_PER_ROW
    } else {
        RESIDENT_MARGINAL_BYTES_PER_ROW
    };
    (available_headroom_bytes, marginal_bytes_per_row)
}

/// Records one completed context-copy verification round into both the
/// proposer's rolling hit rate and `DraftPolicy`'s match-length bucket table
/// without mixing verify-only copy timings into the neural latency table.
pub(in crate::qwen3_5_text::inference_execution) fn observe_context_copy_round_in_policy(
    model: &Qwen3_5Model,
    context_copy: &mut ContextCopyProposer,
    copy_match_length: Option<usize>,
    drafted_token_count: usize,
    accepted_token_count: usize,
    verified_row_count: usize,
    round_elapsed_ms: f64,
) {
    context_copy.observe_round(accepted_token_count, drafted_token_count);
    if let Some(policy) = model.reply_measurement.draft_policy.borrow_mut().as_mut() {
        if let Some(match_length) = copy_match_length {
            policy.observe_context_copy(match_length, drafted_token_count, accepted_token_count);
        }
        policy.observe_context_copy_latency(verified_row_count, round_elapsed_ms);
    }
}

/// Captures a cloned sequential constraint snapshot when `active_request` uses
/// structured generation or a non-neutral repetition penalty; returns `None`
/// on unconstrained requests so the zero-sync GPU fast path runs unchanged.
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn build_sequential_logit_constraints(
    active_request: &Qwen3_5EngineRequest,
) -> Option<SequentialLogitConstraints> {
    if active_request.structured_generation.is_none()
        && active_request.repetition_penalty_thousandths == 1_000
    {
        return None;
    }
    Some(SequentialLogitConstraints {
        repetition_penalty_thousandths: active_request.repetition_penalty_thousandths,
        penalized_token_ids: active_request.penalized_token_ids.clone(),
        structured_generation: active_request.structured_generation.clone(),
        thinking_budget_state: active_request.thinking_budget_state.clone(),
    })
}

/// Proposes a headroom-capped `context_copy` chain arbitrated against
/// `DraftPolicy`'s calibrated neural throughput rate, returning both the
/// proposed token chain and the matched context length for outcome grading.
pub(in crate::qwen3_5_text::inference_execution) fn propose_headroom_capped_context_copy(
    model: &Qwen3_5Model,
    context_copy: &mut ContextCopyProposer,
    request_copy_limit: usize,
    available_headroom_bytes: u64,
    marginal_bytes_per_extra_row: u64,
    for_dflash_skip: bool,
) -> (Vec<u32>, Option<usize>) {
    let copied_chain = {
        let policy_borrow = model.reply_measurement.draft_policy.borrow();
        match policy_borrow.as_ref() {
            Some(policy) => {
                let headroom_copy_cap = policy
                    .headroom_capped_copy_rows(
                        available_headroom_bytes,
                        marginal_bytes_per_extra_row,
                    )
                    .saturating_sub(1);
                let copy_limit = request_copy_limit.min(headroom_copy_cap);
                let neural_rate = policy.smoothed_neural_rate_tok_per_ms();
                if for_dflash_skip {
                    context_copy.propose_for_dflash_skip_with_policy(
                        copy_limit,
                        policy,
                        neural_rate,
                    )
                } else {
                    context_copy.propose_with_policy(copy_limit, policy, neural_rate)
                }
            }
            None if for_dflash_skip => context_copy.propose_for_dflash_skip(request_copy_limit),
            None => context_copy.propose(request_copy_limit),
        }
    };
    let copy_match_length = context_copy.take_last_standalone_match_length();
    (copied_chain, copy_match_length)
}

/// Times one steady-state `T = 1` forward step during model load (after one
/// untimed warmup step to compile pipelines) when a drafter or MTP head is
/// hosted and weights are already resident at load time, seeding both
/// `DraftPolicy` and `DraftRoundCosts` before the first user reply arrives.
///
/// Paged/hybrid MoE models defer `astro_expert_cache` seating until
/// `decode_expert_memory_handoff` on the first request; skipping the load-time
/// pass avoids cold SSD reads during load and lets `DraftPolicy` initialize
/// with the true post-handoff residency profile on the first decode round.
pub(in crate::qwen3_5_text::inference_execution) fn seed_draft_baseline_at_load(
    model: &Qwen3_5Model,
) {
    let has_speculative_drafter =
        model.optional_accelerators.draft_runtime.is_some() || model.mtp_draft_token_count() > 0;
    let is_resident_at_load = model.config.expert_count() == 0
        || model.expert_memory_mode() == ipc_protocol::ExpertMemoryMode::Resident;
    if !has_speculative_drafter || !is_resident_at_load {
        return;
    }
    ensure_model_draft_policy(model);
    let Some(elapsed) = measure_load_time_plain_token_step(model) else {
        return;
    };
    let elapsed_ms = elapsed.as_secs_f64() * 1_000.0;
    model
        .reply_measurement
        .draft_round_costs
        .seed_warmup_plain_token(elapsed);
    if let Some(policy) = model.reply_measurement.draft_policy.borrow_mut().as_mut() {
        policy.seed_baseline_step_ms(elapsed_ms);
    }
    tracing::info!(
        baseline_step_milliseconds = elapsed_ms,
        "seeded DraftPolicy T=1 baseline during model load warmup"
    );
}

fn measure_load_time_plain_token_step(model: &Qwen3_5Model) -> Option<Duration> {
    let layout = model.astro_decoder_state_cache_layout();
    // Run the identical (token_id=0, pos=0) step twice on fresh states: pass 0
    // compiles Metal pipelines and warms the exact routed experts for this
    // token, so pass 1 measures steady-state T=1 latency with zero cold misses.
    let mut untimed_state = empty_warmup_decoder_state(model, layout)?;
    run_single_warmup_token(model, 0, 0, &mut untimed_state)?;
    drop(untimed_state);
    let mut timed_state = empty_warmup_decoder_state(model, layout)?;
    let started_at = Instant::now();
    run_single_warmup_token(model, 0, 0, &mut timed_state)?;
    let elapsed = started_at.elapsed();
    (!elapsed.is_zero()).then_some(elapsed)
}

fn empty_warmup_decoder_state(
    model: &Qwen3_5Model,
    layout: &crate::AstroDecoderStateCacheLayout,
) -> Option<RequestDecoderStateStack> {
    let mut state = RequestDecoderStateStack::
        empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
            layout,
            model.chunking.full_attention_key_value_growth_tokens,
        )
        .ok()?;
    model
        .flash_next()
        .install_empty_qwen4_exp_state_if_needed(&mut state)
        .ok()?;
    Some(state)
}

fn run_single_warmup_token(
    model: &Qwen3_5Model,
    token_id: u32,
    position: u32,
    request_decoder_state: &mut RequestDecoderStateStack,
) -> Option<()> {
    model.begin_decode_astro_expert_cache_forward_of_rows(1);
    let forward = model.forward_chunk(&[token_id], position, request_decoder_state);
    model.end_decode_astro_expert_cache_forward();
    forward.ok()?;
    Some(())
}

fn target_cost_profile_for_model(model: &Qwen3_5Model) -> DraftTargetCostProfile {
    if model.config.expert_count() == 0 {
        DraftTargetCostProfile::Dense
    } else if is_streamed_moe(model) {
        DraftTargetCostProfile::SparseMoeStreamed
    } else {
        DraftTargetCostProfile::SparseMoeResident
    }
}

fn is_streamed_moe(model: &Qwen3_5Model) -> bool {
    // Check live decode residency rather than request-wide `observed_expert_memory_mode()`:
    // a hybrid model that briefly evicted experts during SSD KV restore and re-warmed
    // 100% of layers before decode executes resident MoE math with zero SSD reads (#3697).
    model.config.expert_count() > 0 && !model.all_streamable_weights_are_resident()
}

fn max_verify_rows_for_model(model: &Qwen3_5Model) -> usize {
    if let Some(draft_runtime) = model.optional_accelerators.draft_runtime.as_deref() {
        return (draft_runtime.tree_options.node_budget + 1).clamp(1, MAXIMUM_POLICY_VERIFY_ROWS);
    }
    if model.config.expert_count() > 0 {
        8
    } else {
        MAXIMUM_POLICY_VERIFY_ROWS
    }
}

/// Upper bound on verify rows planned for one draft-tree or context-copy round,
/// capped by both the drafter/dense-widener budget and `DraftPolicy` headroom.
pub(in crate::qwen3_5_text::inference_execution) fn planned_verify_rows_for_round(
    model: &Qwen3_5Model,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    used_copied_chain: bool,
    copied_len: usize,
    dense_block_row_limit: Option<usize>,
    available_headroom_bytes: u64,
    marginal_bytes_per_extra_row: u64,
) -> usize {
    let base_rows = if used_copied_chain {
        copied_len + 1
    } else {
        let budget_rows = draft_runtime.tree_options.node_budget + 1;
        dense_block_row_limit.map_or(budget_rows, |limit| budget_rows.min(limit))
    };
    let policy_cap = model
        .reply_measurement
        .draft_policy
        .borrow()
        .as_ref()
        .map_or(base_rows, |policy| {
            let headroom_cap = if used_copied_chain {
                DraftPolicy::headroom_capped_copy_rows
            } else {
                DraftPolicy::headroom_capped_max_rows
            };
            headroom_cap(
                policy,
                available_headroom_bytes,
                marginal_bytes_per_extra_row,
            )
        });
    base_rows.min(policy_cap).max(1)
}

/// Feeds one completed draft-tree or context-copy round into `DraftPolicy`,
/// `DenseBlockWidener`, and `DraftRoundCosts`.
pub(in crate::qwen3_5_text::inference_execution) fn observe_completed_draft_tree_round(
    model: &Qwen3_5Model,
    context_copy: &mut ContextCopyProposer,
    dense_block_widener: &mut DenseBlockWidener,
    round_outcome: &DraftTreeRoundOutcome,
    round_elapsed_ms: f64,
    used_copied_chain: bool,
    copy_match_length: Option<usize>,
) {
    if used_copied_chain {
        observe_context_copy_round_in_policy(
            model,
            context_copy,
            copy_match_length,
            round_outcome.drafted_token_count,
            round_outcome.accepted_proposal_count,
            round_outcome.verified_row_count,
            round_elapsed_ms,
        );
        return;
    }
    if model.config.expert_count() == 0 {
        let kept_rows = round_outcome.accepted_proposal_count + 1;
        dense_block_widener.observe_round(kept_rows, round_outcome.verified_row_count);
    }
    if let Some(policy) = model.reply_measurement.draft_policy.borrow_mut().as_mut() {
        if round_outcome.verified_row_count <= 1 {
            // Exclude drafter latency from the T=1 plain decode scale.
            let verify_only_ms = round_outcome.stages.verify.elapsed.as_secs_f64() * 1_000.0;
            policy.observe_latency(1, verify_only_ms);
        } else {
            let draft_elapsed_ms = round_outcome.stages.draft.elapsed.as_secs_f64() * 1_000.0;
            policy.observe_neural_draft_latency(draft_elapsed_ms);
            policy.observe_round(
                round_outcome.verified_row_count,
                round_elapsed_ms,
                &round_outcome.step_confidences,
                round_outcome.accepted_proposal_count,
            );
        }
        if let Some(baseline_ms) = policy.baseline_step_ms() {
            model
                .reply_measurement
                .draft_round_costs
                .refine_warmup_plain_token_seconds(baseline_ms / 1_000.0);
        }
    }
}

/// Maximum linear copied nodes that still fit the row-exact tree attention
/// kernel tile budget (`row_count * query_group <= 128`, capped at 16 rows).
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn maximum_copied_nodes_for_tree_target(
    model: &Qwen3_5Model,
) -> usize {
    let query_group = query_heads_per_key_value_head(
        model.config.query_head_count(),
        model.config.key_value_head_count(),
    )
    .max(1) as usize;
    let maximum_rows = (128 / query_group).min(16);
    maximum_rows.saturating_sub(1)
}
