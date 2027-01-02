//! Shared family-agnostic DFlash2 + `ContextCopyProposer` decode loop driver,
//! payoff cooldown governance, and `ReplyDraftingRecord` accounting.
//!
//! Used by both `serving_shell` (`qwen35-dense`, `qwen35-moe`, `prism-ternary`)
//! and `inkling2` so every text family shares one tested speculative execution
//! engine with zero duplication.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use engine_core::inference_engine::InferenceEngineError;
use engine_core::speculative_decoding::draft_policy::{DenseBlockWidener, DraftPolicy};
use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};
use mlx_bridge::MlxArray;

use crate::engine_errors::{fatal_engine_error, fatal_runtime_error};
use crate::engine_request::TextEngineRequest;
use crate::generation_loop::decode_step::ActiveRequestAdvance;
use crate::generation_loop::execution_core::TextExecutionCore;
use crate::generation_loop::generated_token_emission::{
    build_generated_token_emission, generated_token_will_be_terminal,
    synchronize_generated_token_id,
};
use crate::generation_loop::serving_artifact::TextServingArtifact;
use crate::model::TextServingModel;
use crate::model::text_model::TextModel;
use crate::serving_shell::draft_cost_ledger::HybridDraftRoundCostLedger;
use crate::speculative::context_copy_proposer::ContextCopyProposer;
use crate::speculative::draft_policy_runtime::{
    CompletedDraftRoundObservation, HeadroomCopyProposalRequest, RoundPlanningRequest,
    available_speculative_headroom_bytes, max_verify_rows_for_target,
    maximum_copied_nodes_for_query_group, observe_completed_draft_tree_round, planned_verify_rows,
    propose_headroom_capped_copy, target_cost_profile,
};
use crate::speculative::draft_round_payoff::{DraftRoundPayoff, NextReplyStep};
use crate::speculative::draft_round_target::DraftRoundModel;
use crate::speculative::draft_session::DraftSession;
use crate::speculative::draft_tree_round::{
    DraftTreeRoundOutcome, DraftTreeRoundRequest, resolve_capture_tap_layer_ids,
    run_draft_tree_round,
};
use crate::speculative::engine_draft_runtime::SpeculativeDraftRuntime;
use crate::speculative::reply_drafting_record::{
    ReplyDraftingContext, resolve_reply_skip_reason, statistics_without_undelivered_drafts,
};
use crate::speculative::sequential_constrained_verification::SequentialLogitConstraints;
use crate::speculative::speculation_session_admission::verification_token_choice_for_strategy;
pub use crate::speculative::speculative_prompt_taps::{
    append_prompt_stretch_taps, capped_prompt_tap_horizon, ensure_reply_drafting_session,
    prepare_prompt_stretch_tap_capture, request_allows_drafting,
};

/// Active per-reply DFlash2 + context-copy drafting state shared across families.
pub struct ReplyDraftingState {
    pub session: DraftSession,
    pub emission_queue: VecDeque<u32>,
    pub payoff: DraftRoundPayoff,
    pub tokens_decided_by_last_step: u32,
    pub last_round_elapsed: Option<Duration>,
    pub context_copy: ContextCopyProposer,
    pub dense_block_widener: DenseBlockWidener,
    pub has_indexed_first_reply_token: bool,
}

impl ReplyDraftingState {
    #[must_use]
    pub fn undelivered_token_count(&self) -> usize {
        self.emission_queue.len()
    }

    #[must_use]
    pub fn is_cooling_down(&self) -> bool {
        self.payoff.is_cooling_down()
    }
}

/// Request extension carried on [`TextEngineRequest`] for families driven by
/// [`advance_draft_tree_if_admitted`].
#[derive(Default)]
pub struct SpeculativeRequestExtension {
    pub drafting: Option<ReplyDraftingState>,
    pub drafting_skip_reason: Option<DraftingSkipReason>,
    pub drafting_statistics: RequestDraftingStatistics,
}

/// Family-supplied hooks connecting a loaded model to the shared speculative
/// decode driver.
pub trait SpeculativeDecodeModel: TextModel + TextServingModel {
    type RoundTarget: DraftRoundModel;

    fn draft_runtime(&self) -> Option<&SpeculativeDraftRuntime>;
    fn draft_load_skip_reason(&self) -> Option<DraftingSkipReason>;
    fn draft_cost_ledger(&self) -> &HybridDraftRoundCostLedger;
    fn draft_policy(&self) -> &RefCell<Option<DraftPolicy>>;
    fn is_streamed_moe(&self) -> bool;
    fn expert_count(&self) -> u32;
    fn query_and_kv_head_counts(&self) -> (u32, u32);
    fn candidate_verify_widths(&self) -> &'static [usize];
    fn draft_round_target(&self) -> &Self::RoundTarget;

    /// Lazily initializes or re-targets `DraftPolicy` when expert residency
    /// changes between resident and streamed MoE modes.
    fn ensure_draft_policy(&self) {
        let expert_count = self.expert_count();
        let desired_profile = target_cost_profile(expert_count, self.is_streamed_moe());
        let node_budget = self
            .draft_runtime()
            .map(|draft_rt| draft_rt.tree_options.node_budget);
        let max_verify_rows = max_verify_rows_for_target(node_budget, expert_count);
        let mut policy_slot = self.draft_policy().borrow_mut();
        match policy_slot.as_mut() {
            Some(existing) => existing.update_profile_if_changed(desired_profile),
            None => *policy_slot = Some(DraftPolicy::new(desired_profile, max_verify_rows)),
        }
    }

    fn begin_decode_forward_of_rows(&self, _planned_rows: usize) {}
    fn end_decode_forward(&self) {}
    fn prepare_request_before_draft_round(
        &self,
        _active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }

    fn configure_draft_session(&self, _session: &mut DraftSession, _input_token_ids: &[u32]) {}
}

/// Advances one speculative decode step (draining a queued token or running a
/// new policy-governed draft round), or returns `Ok(None)` to fall back to
/// plain single-token decode.
pub fn advance_draft_tree_if_admitted<M, A>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    forced_thinking_transition_token_id: Option<u32>,
) -> Result<Option<ActiveRequestAdvance>, InferenceEngineError>
where
    M: SpeculativeDecodeModel,
    A: TextServingArtifact,
{
    let Some(drafting) = active_request.engine_extension.drafting.as_mut() else {
        return Ok(None);
    };
    if drafting.emission_queue.len() > 1
        && let Some(queued_id) = drafting.emission_queue.pop_front()
    {
        return emit_decided_draft_token(core, active_request, queued_id).map(Some);
    }
    let has_taps = drafting.session.has_pending_tap_rows();
    let can_stay = drafting.payoff.has_stopped_rounds()
        || is_draft_step_admitted(
            core,
            active_request,
            forced_thinking_transition_token_id,
            has_taps,
        );
    if !can_stay {
        record_step_exit_reason(active_request, has_taps);
        restore_queue_tail_to_pending(core, active_request)?;
        return Ok(None);
    }
    match settle_next_payoff_step(core, active_request)? {
        Some(NextReplyStep::Round) => {
            let taps_ready = active_request
                .engine_extension
                .drafting
                .as_ref()
                .is_some_and(|d| d.session.has_pending_tap_rows());
            if !is_draft_step_admitted(
                core,
                active_request,
                forced_thinking_transition_token_id,
                taps_ready,
            ) {
                record_step_exit_reason(active_request, taps_ready);
                restore_queue_tail_to_pending(core, active_request)?;
                return Ok(None);
            }
            let Some(bonus_token_id) = pop_bonus_token_for_round(active_request)? else {
                return Ok(None);
            };
            execute_one_draft_round_step(core, active_request, bonus_token_id).map(Some)
        }
        Some(NextReplyStep::PlainToken) | None => Ok(None),
    }
}

/// Returns the tap layer IDs to capture during a plain-token step while a
/// speculative session is paused in payoff cooldown.
pub fn paused_plain_token_tap_ids<M, A>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &TextEngineRequest<SpeculativeRequestExtension>,
) -> Option<Vec<i32>>
where
    M: SpeculativeDecodeModel,
{
    let should_capture = active_request
        .engine_extension
        .drafting
        .as_ref()
        .is_some_and(|d| d.payoff.should_capture_plain_token_taps());
    if !should_capture {
        return None;
    }
    let draft_runtime = core.model.as_ref()?.draft_runtime()?;
    Some(resolve_capture_tap_layer_ids(
        false,
        &draft_runtime.drafter_configuration,
    ))
}

/// Hands captured tap rows from a plain-token decode step to a paused drafting
/// session so it can resume seamlessly once cooldown ends.
pub fn hand_paused_plain_token_taps<M, A>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    committed_token_id: u32,
    captured_taps: &[MlxArray],
    first_tap_position: i32,
    max_horizon_rows: i32,
) where
    M: SpeculativeDecodeModel,
{
    let Some(loaded) = core.model.as_ref() else {
        return;
    };
    if let Some(drafting) = active_request.engine_extension.drafting.as_mut()
        && drafting.payoff.has_stopped_rounds()
    {
        drafting
            .context_copy
            .extend_committed(&[committed_token_id]);
        drafting
            .session
            .note_committed_tokens(&[committed_token_id]);
        if drafting.payoff.should_capture_plain_token_taps()
            && let Some(draft_runtime) = loaded.draft_runtime()
        {
            let horizon = capped_prompt_tap_horizon(
                draft_runtime.drafter_configuration.context_row_limit(),
                max_horizon_rows,
            );
            let result = drafting
                .session
                .append_tap_rows(
                    TextServingModel::runtime(loaded),
                    Some(horizon),
                    captured_taps,
                    first_tap_position,
                )
                .and_then(|()| {
                    drafting
                        .session
                        .evaluate_pending_tap_rows(TextServingModel::runtime(loaded))
                });
            if result.is_err() {
                active_request.engine_extension.drafting_skip_reason =
                    Some(DraftingSkipReason::NoPromptTaps);
                active_request.engine_extension.drafting = None;
            }
        }
    }
}

/// Collects final per-request drafting statistics and resolved skip reason.
pub fn collect_reply_drafting_statistics<M, A>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
) -> RequestDraftingStatistics
where
    M: SpeculativeDecodeModel,
{
    let (has_open_session, ended_in_cooldown, undelivered_count) =
        match active_request.engine_extension.drafting.as_ref() {
            Some(drafting) => (
                true,
                drafting.is_cooling_down(),
                drafting.undelivered_token_count(),
            ),
            None => (false, false, 0),
        };
    let mut stats = statistics_without_undelivered_drafts(
        active_request.engine_extension.drafting_statistics,
        undelivered_count,
    );
    let (load_skip, has_hosted_drafter) = match core.model.as_ref() {
        Some(loaded) => (
            loaded.draft_load_skip_reason(),
            loaded.draft_runtime().is_some(),
        ),
        None => (None, false),
    };
    stats.skip_reason = resolve_reply_skip_reason(
        stats.round_count,
        active_request.engine_extension.drafting_skip_reason,
        ReplyDraftingContext {
            draft_load_skip_reason: load_skip,
            has_hosted_drafter,
            writes_replies_without_the_hosted_drafter: false,
            has_active_mtp: false,
            has_open_draft_tree_session: has_open_session,
            ended_in_payoff_cooldown: ended_in_cooldown,
            request_settings_allow_drafting: request_allows_drafting(active_request),
            thinking_budget_exhausted: active_request.is_forcing_thinking_transition(),
        },
    );
    stats
}

fn is_draft_step_admitted<M: SpeculativeDecodeModel, A>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &TextEngineRequest<SpeculativeRequestExtension>,
    forced_thinking_transition_token_id: Option<u32>,
    has_pending_taps: bool,
) -> bool {
    let node_budget = core
        .model
        .as_ref()
        .and_then(SpeculativeDecodeModel::draft_runtime)
        .map_or(0, |rt| rt.tree_options.node_budget);
    let thinking_fits = active_request
        .remaining_thinking_tokens_after_next()
        .is_none_or(|remaining| remaining >= node_budget);
    forced_thinking_transition_token_id.is_none()
        && thinking_fits
        && has_pending_taps
        && request_allows_drafting(active_request)
}

fn settle_next_payoff_step<M: SpeculativeDecodeModel, A: TextServingArtifact>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
) -> Result<Option<NextReplyStep>, InferenceEngineError> {
    let loaded = core.loaded_model()?;
    let has_pending = active_request.pending_generated_token.is_some();
    let Some(drafting) = active_request.engine_extension.drafting.as_mut() else {
        return Ok(None);
    };
    if drafting.emission_queue.is_empty() && !has_pending {
        return Ok(None);
    }
    let was_paused = drafting.payoff.has_stopped_rounds();
    let (decided_tokens, measured_elapsed) = if was_paused {
        drafting.last_round_elapsed = None;
        (1, None)
    } else {
        (
            std::mem::take(&mut drafting.tokens_decided_by_last_step),
            drafting.last_round_elapsed.take(),
        )
    };
    let next_step = drafting.payoff.next_step(
        Instant::now(),
        decided_tokens,
        measured_elapsed,
        loaded.draft_cost_ledger(),
    );
    if next_step == NextReplyStep::PlainToken && !was_paused {
        if drafting.payoff.is_cooling_down() {
            active_request.engine_extension.drafting_skip_reason =
                Some(DraftingSkipReason::PayoffStop);
            if drafting
                .payoff
                .should_release_drafter_context_for_cooldown()
            {
                drafting
                    .session
                    .clear_pending_and_context_preserving_shortlist();
            }
        }
        if let Some(unrun_token_id) = drafting.emission_queue.pop_front() {
            let array = TextServingModel::runtime(loaded)
                .array_from_u32(&[unrun_token_id], &[1, 1])
                .map_err(fatal_runtime_error)?;
            active_request.pending_generated_token = Some(array);
        }
    }
    Ok(Some(next_step))
}

fn restore_queue_tail_to_pending<M: SpeculativeDecodeModel, A: TextServingArtifact>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
) -> Result<(), InferenceEngineError> {
    let Some(mut drafting) = active_request.engine_extension.drafting.take() else {
        return Ok(());
    };
    if let Some(unrun_token_id) = drafting.emission_queue.pop_front() {
        let array = TextServingModel::runtime(core.loaded_model()?)
            .array_from_u32(&[unrun_token_id], &[1, 1])
            .map_err(fatal_runtime_error)?;
        active_request.pending_generated_token = Some(array);
    }
    Ok(())
}

fn execute_one_draft_round_step<M: SpeculativeDecodeModel, A: TextServingArtifact>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    bonus_token_id: u32,
) -> Result<ActiveRequestAdvance, InferenceEngineError> {
    if generated_token_will_be_terminal(
        &core.end_of_sequence_token_ids,
        active_request,
        bonus_token_id,
    ) {
        let ext = &mut active_request.engine_extension;
        if ext.drafting_statistics.round_count == 0 && ext.drafting_skip_reason.is_none() {
            ext.drafting_skip_reason = Some(DraftingSkipReason::ReplyTooShort);
        }
        return emit_decided_draft_token(core, active_request, bonus_token_id);
    }
    let loaded = core.loaded_model()?;
    loaded.prepare_request_before_draft_round(active_request)?;
    let Some(draft_runtime) = loaded.draft_runtime() else {
        return Err(fatal_engine_error(
            "draft round started without a loaded drafter",
        ));
    };
    let Some(mut drafting) = active_request.engine_extension.drafting.take() else {
        return Err(fatal_engine_error(
            "draft round lost per-request drafting state",
        ));
    };
    let round_outcome = run_policy_governed_draft_round(
        loaded,
        active_request,
        draft_runtime,
        &mut drafting,
        bonus_token_id,
    )?;
    let decided_tokens = &round_outcome.emitted_token_ids[1..];
    drafting.context_copy.extend_committed(decided_tokens);
    drafting.session.note_committed_tokens(decided_tokens);
    active_request.advance_position(decided_tokens.len())?;
    let forwarded_tokens =
        &round_outcome.emitted_token_ids[..round_outcome.emitted_token_ids.len() - 1];
    active_request.record_committed_tokens_and_maybe_capture_thinking_end(
        forwarded_tokens,
        core.think_end_token_id,
        false,
    );
    drafting
        .emission_queue
        .extend(decided_tokens.iter().copied());
    drafting.tokens_decided_by_last_step =
        u32::try_from(decided_tokens.len()).unwrap_or(u32::MAX);
    drafting.last_round_elapsed = Some(round_outcome.stages.total_elapsed());
    active_request.engine_extension.drafting = Some(drafting);
    if active_request.engine_extension.drafting_skip_reason == Some(DraftingSkipReason::PayoffStop)
    {
        active_request.engine_extension.drafting_skip_reason = None;
    }
    active_request
        .engine_extension
        .drafting_statistics
        .record_round(
            u32::try_from(round_outcome.drafted_token_count).unwrap_or(u32::MAX),
            u32::try_from(round_outcome.accepted_proposal_count).unwrap_or(u32::MAX),
        );
    emit_decided_draft_token(core, active_request, bonus_token_id)
}

fn emit_decided_draft_token<M: SpeculativeDecodeModel, A: TextServingArtifact>(
    core: &TextExecutionCore<M, SpeculativeRequestExtension, A>,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    token_id: u32,
) -> Result<ActiveRequestAdvance, InferenceEngineError> {
    if active_request.repetition_penalty_thousandths != 1_000 {
        active_request.observe_penalized_token_id(token_id);
    }
    let loaded = core.loaded_model()?;
    let snapshot = loaded.memory_snapshot_for_telemetry()?;
    let emission = build_generated_token_emission(
        loaded,
        &core.end_of_sequence_token_ids,
        active_request,
        token_id,
        Some(&snapshot),
    )?;
    Ok(emission.into_active_request_advance())
}

fn pop_bonus_token_for_round(
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
) -> Result<Option<u32>, InferenceEngineError> {
    if let Some(drafting) = active_request.engine_extension.drafting.as_mut()
        && let Some(queued_id) = drafting.emission_queue.pop_front()
    {
        return Ok(Some(queued_id));
    }
    let Some(pending_array) = active_request.pending_generated_token.take() else {
        return Ok(None);
    };
    active_request.record_initial_pending_successor_first_decode_time();
    let token_id = synchronize_generated_token_id(active_request, &pending_array)?;
    Ok(Some(token_id))
}

fn record_step_exit_reason(
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    has_pending_taps: bool,
) {
    if active_request
        .engine_extension
        .drafting_statistics
        .round_count
        > 0
        || active_request
            .engine_extension
            .drafting_skip_reason
            .is_some()
    {
        return;
    }
    active_request.engine_extension.drafting_skip_reason = Some(if !has_pending_taps {
        DraftingSkipReason::NoPromptTaps
    } else {
        DraftingSkipReason::RequestSettings
    });
}

struct PlannedDraftRoundInputs {
    headroom_bytes: u64,
    bytes_per_extra_row: u64,
    copied_chain: Vec<u32>,
    copy_match_length: Option<usize>,
    expert_count: u32,
    dense_rows: Option<usize>,
    planned_rows: usize,
}

fn plan_draft_round_inputs<M: SpeculativeDecodeModel>(
    loaded: &M,
    active_request: &TextEngineRequest<SpeculativeRequestExtension>,
    draft_runtime: &SpeculativeDraftRuntime,
    drafting: &mut ReplyDraftingState,
) -> PlannedDraftRoundInputs {
    let (headroom_bytes, bytes_per_extra_row) = available_speculative_headroom_bytes(
        TextServingModel::runtime(loaded),
        loaded.is_streamed_moe(),
    );
    let (query_heads, kv_heads) = loaded.query_and_kv_head_counts();
    let out_left = usize::from(
        active_request
            .maximum_output_tokens
            .saturating_sub(active_request.generated_token_count.saturating_add(1)),
    );
    let copy_limit = out_left.min(maximum_copied_nodes_for_query_group(query_heads, kv_heads));
    let (copied_chain, copy_match_length) = propose_headroom_capped_copy(
        loaded.draft_policy().borrow().as_ref(),
        &mut drafting.context_copy,
        HeadroomCopyProposalRequest {
            request_copy_limit: copy_limit,
            available_headroom_bytes: headroom_bytes,
            marginal_bytes_per_extra_row: bytes_per_extra_row,
            for_dflash_skip: true,
        },
    );
    let expert_count = loaded.expert_count();
    let dense_rows = (expert_count == 0).then(|| drafting.dense_block_widener.current_block_rows());
    let planned_rows = planned_verify_rows(&RoundPlanningRequest {
        policy: loaded.draft_policy().borrow().as_ref(),
        draft_runtime,
        used_copied_chain: !copied_chain.is_empty(),
        copied_len: copied_chain.len(),
        dense_block_row_limit: dense_rows,
        available_headroom_bytes: headroom_bytes,
        marginal_bytes_per_extra_row: bytes_per_extra_row,
    });
    PlannedDraftRoundInputs {
        headroom_bytes,
        bytes_per_extra_row,
        copied_chain,
        copy_match_length,
        expert_count,
        dense_rows,
        planned_rows,
    }
}

fn run_policy_governed_draft_round<M: SpeculativeDecodeModel>(
    loaded: &M,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    draft_runtime: &SpeculativeDraftRuntime,
    drafting: &mut ReplyDraftingState,
    bonus_token_id: u32,
) -> Result<DraftTreeRoundOutcome, InferenceEngineError> {
    if !drafting.has_indexed_first_reply_token {
        drafting.context_copy.extend_committed(&[bonus_token_id]);
        drafting.session.note_committed_tokens(&[bonus_token_id]);
        drafting.has_indexed_first_reply_token = true;
    }
    loaded.ensure_draft_policy();
    let plan = plan_draft_round_inputs(loaded, active_request, draft_runtime, drafting);
    let has_copy = !plan.copied_chain.is_empty();
    let constraints = build_logit_constraints_if_active(active_request);
    let token_choice = verification_token_choice_for_strategy(&active_request.sampling_strategy)
        .ok_or_else(|| {
            fatal_engine_error("draft-tree round requires a reproducible sampling strategy")
        })?;
    let started_at = Instant::now();
    loaded.begin_decode_forward_of_rows(plan.planned_rows);
    let round_result = {
        let policy_ref = loaded.draft_policy().borrow();
        let request = DraftTreeRoundRequest::policy_governed(
            bonus_token_id,
            active_request.next_position_tokens,
            token_choice,
            policy_ref.as_ref(),
            loaded.candidate_verify_widths(),
            plan.headroom_bytes,
            plan.bytes_per_extra_row,
            plan.dense_rows,
            constraints.as_ref(),
            &plan.copied_chain,
        );
        run_draft_tree_round(
            loaded.draft_round_target(),
            &mut active_request.request_decoder_state,
            draft_runtime,
            &mut drafting.session,
            &request,
        )
    };
    loaded.end_decode_forward();
    let outcome = round_result?;
    observe_completed_draft_tree_round(
        loaded.draft_policy().borrow_mut().as_mut(),
        &mut drafting.context_copy,
        &mut drafting.dense_block_widener,
        CompletedDraftRoundObservation {
            expert_count: plan.expert_count,
            round_outcome: &outcome,
            round_elapsed_ms: started_at.elapsed().as_secs_f64() * 1_000.0,
            used_copied_chain: has_copy,
            copy_match_length: plan.copy_match_length,
        },
    );
    Ok(outcome)
}

fn build_logit_constraints_if_active(
    active_request: &TextEngineRequest<SpeculativeRequestExtension>,
) -> Option<SequentialLogitConstraints> {
    let constraints = SequentialLogitConstraints {
        repetition_penalty_thousandths: active_request.repetition_penalty_thousandths,
        penalized_token_ids: active_request.penalized_token_ids.clone(),
        structured_generation: active_request.structured_generation.clone(),
        thinking_budget_state: active_request.thinking_budget_state.clone(),
    };
    constraints.is_active().then_some(constraints)
}
