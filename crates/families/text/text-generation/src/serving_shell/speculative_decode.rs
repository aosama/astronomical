//! Speculative DFlash2 + `ContextCopyProposer` decode execution, payoff
//! cooldown governance, and `ReplyDraftingRecord` telemetry for
//! [`HybridTextInferenceExecution`].

use std::time::Instant;

use engine_core::inference_engine::InferenceEngineError;
use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};
use mlx_bridge::MlxArray;

use super::backend::HybridServingBackend;
use super::engine::{HybridEngineRequest, HybridReplyDrafting, HybridTextInferenceExecution};
use super::loaded_model::HybridLoadedModel;
use super::prompt_reading::{effective_prompt_tap_horizon, request_allows_drafting};
use crate::engine_errors::{fatal_engine_error, fatal_runtime_error};
use crate::generation_loop::decode_step::ActiveRequestAdvance;
use crate::generation_loop::generated_token_emission::{
    build_generated_token_emission, generated_token_will_be_terminal,
    synchronize_generated_token_id,
};
use crate::layers::hybrid_model::HybridLayerForwardModel;
use crate::model::TextServingModel;
use crate::model::text_model::TextModel;
use crate::speculative::draft_policy_runtime::{
    CompletedDraftRoundObservation, HeadroomCopyProposalRequest, RoundPlanningRequest,
    available_speculative_headroom_bytes, maximum_copied_nodes_for_query_group,
    observe_completed_draft_tree_round, planned_verify_rows, propose_headroom_capped_copy,
};
use crate::speculative::draft_round_payoff::NextReplyStep;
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

impl<B: HybridServingBackend> HybridTextInferenceExecution<B> {
    pub(super) fn advance_draft_tree_if_admitted(
        &mut self,
        active_request: &mut HybridEngineRequest,
        forced_thinking_transition_token_id: Option<u32>,
    ) -> Result<Option<ActiveRequestAdvance>, InferenceEngineError> {
        let Some(drafting) = active_request.engine_extension.drafting.as_mut() else {
            return Ok(None);
        };
        if drafting.emission_queue.len() > 1
            && let Some(queued_id) = drafting.emission_queue.pop_front()
        {
            return self
                .emit_decided_draft_token(active_request, queued_id)
                .map(Some);
        }
        let has_taps = drafting.session.has_pending_tap_rows();
        let can_stay = drafting.payoff.has_stopped_rounds()
            || self.is_draft_step_admitted(
                active_request,
                forced_thinking_transition_token_id,
                has_taps,
            );
        if !can_stay {
            record_step_exit_reason(active_request, has_taps);
            self.restore_queue_tail_to_pending(active_request)?;
            return Ok(None);
        }
        match self.settle_next_payoff_step(active_request)? {
            Some(NextReplyStep::Round) => {
                let taps_ready = active_request
                    .engine_extension
                    .drafting
                    .as_ref()
                    .is_some_and(|d| d.session.has_pending_tap_rows());
                if !self.is_draft_step_admitted(
                    active_request,
                    forced_thinking_transition_token_id,
                    taps_ready,
                ) {
                    record_step_exit_reason(active_request, taps_ready);
                    self.restore_queue_tail_to_pending(active_request)?;
                    return Ok(None);
                }
                let Some(bonus_token_id) = pop_bonus_token_for_round(active_request)? else {
                    return Ok(None);
                };
                self.execute_one_draft_round_step(active_request, bonus_token_id)
                    .map(Some)
            }
            Some(NextReplyStep::PlainToken) | None => Ok(None),
        }
    }

    fn is_draft_step_admitted(
        &self,
        active_request: &HybridEngineRequest,
        forced_thinking_transition_token_id: Option<u32>,
        has_pending_taps: bool,
    ) -> bool {
        let node_budget = self
            .core
            .model
            .as_ref()
            .and_then(|loaded| loaded.draft_runtime.as_ref())
            .map_or(0, |rt| rt.tree_options.node_budget);
        let thinking_fits = active_request
            .remaining_thinking_tokens_after_next()
            .is_none_or(|remaining| remaining >= node_budget);
        forced_thinking_transition_token_id.is_none()
            && thinking_fits
            && has_pending_taps
            && request_allows_drafting(active_request)
    }

    fn settle_next_payoff_step(
        &self,
        active_request: &mut HybridEngineRequest,
    ) -> Result<Option<NextReplyStep>, InferenceEngineError> {
        let loaded = self.core.loaded_model()?;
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
            &loaded.draft_cost_ledger,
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
                let array = loaded
                    .runtime()
                    .array_from_u32(&[unrun_token_id], &[1, 1])
                    .map_err(fatal_runtime_error)?;
                active_request.pending_generated_token = Some(array);
            }
        }
        Ok(Some(next_step))
    }

    fn restore_queue_tail_to_pending(
        &self,
        active_request: &mut HybridEngineRequest,
    ) -> Result<(), InferenceEngineError> {
        let Some(mut drafting) = active_request.engine_extension.drafting.take() else {
            return Ok(());
        };
        if let Some(unrun_token_id) = drafting.emission_queue.pop_front() {
            let array = self
                .core
                .loaded_model()?
                .runtime()
                .array_from_u32(&[unrun_token_id], &[1, 1])
                .map_err(fatal_runtime_error)?;
            active_request.pending_generated_token = Some(array);
        }
        Ok(())
    }

    fn execute_one_draft_round_step(
        &mut self,
        active_request: &mut HybridEngineRequest,
        bonus_token_id: u32,
    ) -> Result<ActiveRequestAdvance, InferenceEngineError> {
        let is_terminal = generated_token_will_be_terminal(
            &self.core.end_of_sequence_token_ids,
            active_request,
            bonus_token_id,
        );
        if is_terminal {
            let ext = &mut active_request.engine_extension;
            if ext.drafting_statistics.round_count == 0 && ext.drafting_skip_reason.is_none() {
                ext.drafting_skip_reason = Some(DraftingSkipReason::ReplyTooShort);
            }
            return self.emit_decided_draft_token(active_request, bonus_token_id);
        }
        let loaded = self.core.loaded_model()?;
        active_request.reclaim_outgrown_attention_slabs(loaded.runtime())?;
        let Some(draft_runtime) = loaded.draft_runtime.as_ref() else {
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
            self.core.think_end_token_id,
            false,
        );
        drafting
            .emission_queue
            .extend(decided_tokens.iter().copied());
        drafting.tokens_decided_by_last_step =
            u32::try_from(decided_tokens.len()).unwrap_or(u32::MAX);
        drafting.last_round_elapsed = Some(round_outcome.stages.total_elapsed());
        active_request.engine_extension.drafting = Some(drafting);
        if active_request.engine_extension.drafting_skip_reason
            == Some(DraftingSkipReason::PayoffStop)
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
        self.emit_decided_draft_token(active_request, bonus_token_id)
    }

    fn emit_decided_draft_token(
        &self,
        active_request: &mut HybridEngineRequest,
        token_id: u32,
    ) -> Result<ActiveRequestAdvance, InferenceEngineError> {
        if active_request.repetition_penalty_thousandths != 1_000 {
            active_request.observe_penalized_token_id(token_id);
        }
        let loaded = self.core.loaded_model()?;
        let snapshot = loaded.memory_snapshot_for_telemetry()?;
        let emission = build_generated_token_emission(
            loaded,
            &self.core.end_of_sequence_token_ids,
            active_request,
            token_id,
            Some(&snapshot),
        )?;
        Ok(emission.into_active_request_advance())
    }

    pub(super) fn paused_plain_token_tap_ids(
        &self,
        active_request: &HybridEngineRequest,
    ) -> Option<Vec<i32>> {
        let should_capture = active_request
            .engine_extension
            .drafting
            .as_ref()
            .is_some_and(|d| d.payoff.should_capture_plain_token_taps());
        if !should_capture {
            return None;
        }
        let draft_runtime = self.core.model.as_ref()?.draft_runtime.as_ref()?;
        Some(resolve_capture_tap_layer_ids(
            false,
            &draft_runtime.drafter_configuration,
        ))
    }

    pub(super) fn hand_paused_plain_token_taps(
        &self,
        active_request: &mut HybridEngineRequest,
        committed_token_id: u32,
        captured_taps: &[MlxArray],
        first_tap_position: i32,
    ) {
        let Some(loaded) = self.core.model.as_ref() else {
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
                && let Some(draft_runtime) = loaded.draft_runtime.as_ref()
            {
                let horizon = effective_prompt_tap_horizon(
                    draft_runtime.drafter_configuration.context_row_limit(),
                );
                let result = drafting
                    .session
                    .append_tap_rows(
                        loaded.runtime(),
                        Some(horizon),
                        captured_taps,
                        first_tap_position,
                    )
                    .and_then(|()| drafting.session.evaluate_pending_tap_rows(loaded.runtime()));
                if result.is_err() {
                    active_request.engine_extension.drafting_skip_reason =
                        Some(DraftingSkipReason::NoPromptTaps);
                    active_request.engine_extension.drafting = None;
                }
            }
        }
    }

    pub(super) fn collect_reply_drafting_statistics(
        &self,
        active_request: &mut HybridEngineRequest,
    ) -> RequestDraftingStatistics {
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
        let (load_skip, has_hosted_drafter) = match self.core.model.as_ref() {
            Some(loaded) => (
                loaded.draft_load_skip_reason,
                loaded.draft_runtime.is_some(),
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
}

fn pop_bonus_token_for_round(
    active_request: &mut HybridEngineRequest,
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

fn record_step_exit_reason(active_request: &mut HybridEngineRequest, has_pending_taps: bool) {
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

fn plan_draft_round_inputs<B: HybridServingBackend>(
    loaded: &HybridLoadedModel<B>,
    active_request: &HybridEngineRequest,
    draft_runtime: &SpeculativeDraftRuntime,
    drafting: &mut HybridReplyDrafting,
) -> PlannedDraftRoundInputs {
    let (headroom_bytes, bytes_per_extra_row) =
        available_speculative_headroom_bytes(loaded.runtime(), loaded.is_streamed_moe());
    let cfg = loaded.model.hybrid_config();
    let out_left = usize::from(
        active_request
            .maximum_output_tokens
            .saturating_sub(active_request.generated_token_count.saturating_add(1)),
    );
    let copy_limit = out_left.min(maximum_copied_nodes_for_query_group(
        cfg.query_head_count as u32,
        cfg.kv_head_count as u32,
    ));
    let (copied_chain, copy_match_length) = propose_headroom_capped_copy(
        loaded.draft_policy.borrow().as_ref(),
        &mut drafting.context_copy,
        HeadroomCopyProposalRequest {
            request_copy_limit: copy_limit,
            available_headroom_bytes: headroom_bytes,
            marginal_bytes_per_extra_row: bytes_per_extra_row,
            for_dflash_skip: true,
        },
    );
    let expert_count = B::expert_count(&loaded.model);
    let dense_rows = (expert_count == 0).then(|| drafting.dense_block_widener.current_block_rows());
    let planned_rows = planned_verify_rows(&RoundPlanningRequest {
        policy: loaded.draft_policy.borrow().as_ref(),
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

fn run_policy_governed_draft_round<B: HybridServingBackend>(
    loaded: &HybridLoadedModel<B>,
    active_request: &mut HybridEngineRequest,
    draft_runtime: &SpeculativeDraftRuntime,
    drafting: &mut HybridReplyDrafting,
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
    B::begin_decode_forward_of_rows(&loaded.model, plan.planned_rows);
    let round_result = {
        let policy_ref = loaded.draft_policy.borrow();
        let request = DraftTreeRoundRequest::policy_governed(
            bonus_token_id,
            active_request.next_position_tokens,
            token_choice,
            policy_ref.as_ref(),
            loaded.policy.candidate_verify_widths,
            plan.headroom_bytes,
            plan.bytes_per_extra_row,
            plan.dense_rows,
            constraints.as_ref(),
            &plan.copied_chain,
        );
        run_draft_tree_round(
            &loaded.model,
            &mut active_request.request_decoder_state,
            draft_runtime,
            &mut drafting.session,
            &request,
        )
    };
    B::end_decode_forward(&loaded.model);
    let outcome = round_result?;
    observe_completed_draft_tree_round(
        loaded.draft_policy.borrow_mut().as_mut(),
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
    active_request: &HybridEngineRequest,
) -> Option<SequentialLogitConstraints> {
    let constraints = SequentialLogitConstraints {
        repetition_penalty_thousandths: active_request.repetition_penalty_thousandths,
        penalized_token_ids: active_request.penalized_token_ids.clone(),
        structured_generation: active_request.structured_generation.clone(),
        thinking_budget_state: active_request.thinking_budget_state.clone(),
    };
    constraints.is_active().then_some(constraints)
}
