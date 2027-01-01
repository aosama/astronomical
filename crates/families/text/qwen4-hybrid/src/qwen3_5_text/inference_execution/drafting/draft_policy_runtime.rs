//! Thin Qwen 3.5 / Qwen 4 wiring for `DraftPolicy`, delegating family-agnostic
//! width, headroom, copy-arbitration, and round-observation logic to
//! `text_generation::speculative::draft_policy_runtime` (#3173).

use std::time::{Duration, Instant};

use engine_core::speculative_decoding::draft_policy::{DenseBlockWidener, DraftPolicy};
use text_generation::RequestDecoderStateStack;
use text_generation::speculative::draft_policy_runtime as shared_policy;

use crate::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_core::draft_tree_decode::draft_tree_round::DraftTreeRoundOutcome;
use crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use crate::qwen3_5_core::draft_tree_decode::sequential_constrained_verification::SequentialLogitConstraints;
use crate::qwen3_5_text::inference_execution::context_copy_proposer::ContextCopyProposer;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::model::Qwen3_5Model;

/// Ensures `model.reply_measurement.draft_policy` is initialized for `model`'s
/// architecture and residency profile, syncing any recorded `T = 1` baseline.
pub(in crate::qwen3_5_text::inference_execution) fn ensure_model_draft_policy(
    model: &Qwen3_5Model,
) {
    let profile =
        shared_policy::target_cost_profile(model.config.expert_count(), is_streamed_moe(model));
    let mut policy_slot = model.reply_measurement.draft_policy.borrow_mut();
    let policy = policy_slot.get_or_insert_with(|| {
        let max_verify_rows = max_verify_rows_for_model(model);
        DraftPolicy::new(profile, max_verify_rows)
    });
    policy.update_profile_if_changed(profile);
    if !policy.has_baseline_seed()
        && let Some(plain_ms) = model
            .reply_measurement
            .draft_round_costs
            .plain_token_milliseconds()
    {
        policy.seed_baseline_step_ms(plain_ms);
    }
}

/// Discrete candidate verify widths for `model`, governed by the subfamily's
/// explicit [`crate::policy::Qwen4SubfamilyExecutionPolicy`] unless overridden
/// by a hosted `DFlash2` drafter.
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn candidate_verify_widths_for_model(
    model: &Qwen3_5Model,
) -> &'static [usize] {
    let execution_policy = crate::policy::resolve_qwen4_hybrid_execution_policy(
        &model.config,
        crate::policy::detected_host_prompt_chunk_gpu(),
    );
    execution_policy.candidate_verify_widths_for_drafter(
        model.config.expert_count(),
        hosted_dflash_tree_node_budget(model),
    )
}

/// Returns `(available_headroom_bytes, marginal_bytes_per_extra_row)` derived
/// from `model`'s active memory limit and current MLX memory snapshot.
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn available_speculative_headroom_bytes(
    model: &Qwen3_5Model,
) -> (u64, u64) {
    shared_policy::available_speculative_headroom_bytes(model.runtime(), is_streamed_moe(model))
}

/// Records one completed context-copy verification round into both the
/// proposer's rolling hit rate and `DraftPolicy`'s match-length bucket table.
pub(in crate::qwen3_5_text::inference_execution) fn observe_context_copy_round_in_policy(
    model: &Qwen3_5Model,
    context_copy: &mut ContextCopyProposer,
    copy_match_length: Option<usize>,
    drafted_token_count: usize,
    accepted_token_count: usize,
    verified_row_count: usize,
    round_elapsed_ms: f64,
) {
    let mut policy_borrow = model.reply_measurement.draft_policy.borrow_mut();
    shared_policy::observe_context_copy_round(
        policy_borrow.as_mut(),
        context_copy,
        shared_policy::ContextCopyRoundMetrics {
            copy_match_length,
            drafted_token_count,
            accepted_token_count,
            verified_row_count,
            round_elapsed_ms,
        },
    );
}

/// Captures a cloned sequential constraint snapshot when `active_request` uses
/// structured generation or a non-neutral repetition penalty.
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
/// `DraftPolicy`'s calibrated neural throughput rate.
pub(in crate::qwen3_5_text::inference_execution) fn propose_headroom_capped_context_copy(
    model: &Qwen3_5Model,
    context_copy: &mut ContextCopyProposer,
    request_copy_limit: usize,
    available_headroom_bytes: u64,
    marginal_bytes_per_extra_row: u64,
    for_dflash_skip: bool,
) -> (Vec<u32>, Option<usize>) {
    let policy_borrow = model.reply_measurement.draft_policy.borrow();
    shared_policy::propose_headroom_capped_copy(
        policy_borrow.as_ref(),
        context_copy,
        shared_policy::HeadroomCopyProposalRequest {
            request_copy_limit,
            available_headroom_bytes,
            marginal_bytes_per_extra_row,
            for_dflash_skip,
        },
    )
}

/// Times one steady-state `T = 1` forward step during model load (after one
/// untimed warmup step to compile pipelines) when a drafter or MTP head is
/// hosted and weights are already resident at load time.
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

fn is_streamed_moe(model: &Qwen3_5Model) -> bool {
    model.config.expert_count() > 0 && !model.all_streamable_weights_are_resident()
}

fn hosted_dflash_tree_node_budget(model: &Qwen3_5Model) -> Option<usize> {
    model
        .optional_accelerators
        .draft_runtime
        .as_deref()
        .map(|draft_runtime| draft_runtime.tree_options.node_budget)
}

fn max_verify_rows_for_model(model: &Qwen3_5Model) -> usize {
    let execution_policy = crate::policy::resolve_qwen4_hybrid_execution_policy(
        &model.config,
        crate::policy::detected_host_prompt_chunk_gpu(),
    );
    execution_policy.max_verify_rows(hosted_dflash_tree_node_budget(model))
}

/// Upper bound on verify rows planned for one draft-tree or context-copy round.
pub(in crate::qwen3_5_text::inference_execution) fn planned_verify_rows_for_round(
    model: &Qwen3_5Model,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    used_copied_chain: bool,
    copied_len: usize,
    dense_block_row_limit: Option<usize>,
    available_headroom_bytes: u64,
    marginal_bytes_per_extra_row: u64,
) -> usize {
    let policy_borrow = model.reply_measurement.draft_policy.borrow();
    shared_policy::planned_verify_rows(&shared_policy::RoundPlanningRequest {
        policy: policy_borrow.as_ref(),
        draft_runtime,
        used_copied_chain,
        copied_len,
        dense_block_row_limit,
        available_headroom_bytes,
        marginal_bytes_per_extra_row,
    })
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
    let mut policy_borrow = model.reply_measurement.draft_policy.borrow_mut();
    if let Some(baseline_ms) = shared_policy::observe_completed_draft_tree_round(
        policy_borrow.as_mut(),
        context_copy,
        dense_block_widener,
        shared_policy::CompletedDraftRoundObservation {
            expert_count: model.config.expert_count(),
            round_outcome,
            round_elapsed_ms,
            used_copied_chain,
            copy_match_length,
        },
    ) {
        model
            .reply_measurement
            .draft_round_costs
            .refine_warmup_plain_token_seconds(baseline_ms / 1_000.0);
    }
}

/// Maximum linear copied nodes that still fit the row-exact tree attention
/// kernel tile budget.
#[must_use]
pub(in crate::qwen3_5_text::inference_execution) fn maximum_copied_nodes_for_tree_target(
    model: &Qwen3_5Model,
) -> usize {
    shared_policy::maximum_copied_nodes_for_query_group(
        model.config.query_head_count(),
        model.config.key_value_head_count(),
    )
}
