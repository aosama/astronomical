//! Writing a reply in draft tree rounds with a hosted DFlash drafter: the
//! engine's second drafter, beside the multi-token-prediction
//! head of `mtp_reply_drafting`.
//!
//! The two share one place in the decode step
//! (`advance_drafted_generation_if_admitted`), the queue discipline and the
//! emission: a round decides several reply tokens, every queued token but
//! the last has already run through the target, and the last starts the
//! next round. They differ in who proposes. Here the drafter reads the
//! target's hidden rows after a few layers (its taps), proposes a tree of
//! continuations, and the target verifies the whole tree in one pass
//! (`qwen3_5_core::draft_tree_decode`), keeping the chain its own choices
//! follow. Every emitted token is one the target chose itself.
//!
//! A reply stays in rounds only while they decide enough tokens to pay
//! for themselves (`draft_round_payoff`); below that it goes on plain and
//! only its count of plain tokens is kept.
//!
//! A reply drafts only when the drafter has rows to read. The taps are
//! captured while the prompt is read; a prompt restored whole from the
//! `astro_ssd_prompt_cache` leaves none, and that reply is written one
//! token a forward.

use std::collections::VecDeque;

use engine_core::speculative_decoding::draft_policy::DenseBlockWidener;
use text_generation::generation_loop::decode_step::ActiveRequestAdvance;
use text_generation::generation_loop::generated_token_emission::generated_token_will_be_terminal;

use crate::InferenceEngineError;
use crate::qwen3_5_core::draft_tree_decode::draft_tree_round::{
    DraftRoundPolicyInput, DraftSession, DraftTreeRoundRequest, capture_tap_layer_ids,
    run_draft_tree_round,
};
use crate::qwen3_5_core::draft_tree_decode::draft_tree_size::query_heads_per_key_value_head;
use crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use crate::qwen3_5_core::draft_tree_decode::speculation_session_admission::verification_token_choice_for_strategy;
use crate::qwen3_5_text::model::Qwen3_5Model;

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::inference_execution::context_copy_proposer::ContextCopyProposer;
use crate::qwen3_5_text::inference_execution::draft_policy_runtime::{
    available_speculative_headroom_bytes, build_sequential_logit_constraints,
    candidate_verify_widths_for_model, ensure_model_draft_policy,
    observe_context_copy_round_in_policy, propose_headroom_capped_context_copy,
};
use crate::qwen3_5_text::inference_execution::draft_round_payoff::{
    DraftRoundPayoff, NextReplyStep,
};
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::inference_execution::mtp_reply_drafting::{
    pending_token_array, queued_or_pending_token, record_drafted_round, request_can_draft,
    target_token_choice_for,
};

/// The most rows of each tap kept from a prompt for the drafter. Taps are
/// about 50 MB a thousand tokens, held beside a memory limit the model
/// already fills, and a drafter whose context was capped at 2,048 rows kept
/// as many drafts as one with no cap (65.3 and 57.8 against 64.0 and 58.2
/// tokens a second on a first turn and a follow-up).
const STREAMED_DRAFT_TAP_ROW_LIMIT: usize = 4_096;

/// One reply's drafting with a hosted DFlash drafter.
pub(in crate::qwen3_5_text) struct DraftTreeReplyDrafting {
    session: DraftSession,
    /// Reply tokens decided and not yet emitted; the last has not run
    /// through the target.
    emission_queue: VecDeque<u32>,
    /// Whether this reply's rounds are paying (`draft_round_payoff`).
    payoff: DraftRoundPayoff,
    /// Reply tokens the last forward decided, for the payoff's count.
    tokens_decided_by_the_last_step: u32,
    /// Zero-GPU indexed suffix + lazy JSON/diff shadow copier that skips
    /// DFlash drafter passes during verbatim, JSON-escaped, or diff copies.
    context_copy: ContextCopyProposer,
    /// Adaptive `8 <-> 16` drafter block controller for dense targets (#3173).
    dense_block_widener: DenseBlockWidener,
    has_indexed_first_reply_token: bool,
}

impl DraftTreeReplyDrafting {
    /// Bytes this reply's drafting holds for the drafter.
    pub(in crate::qwen3_5_text::inference_execution) fn kept_row_byte_count(&self) -> u64 {
        self.session.kept_row_byte_count()
    }

    /// Reply tokens decided and not yet emitted.
    pub(in crate::qwen3_5_text::inference_execution) fn undelivered_token_count(&self) -> usize {
        self.emission_queue.len()
    }

    /// True while DFlash2 temporarily stepped aside to time one plain target
    /// token for `DraftRoundCosts`. Callers must let the plain 1-token step
    /// run rather than falling through to MTP (which would both hijack the
    /// reply and poison `plain_token_milliseconds` with a queued-token pop).
    pub(in crate::qwen3_5_text::inference_execution) fn is_timing_plain_tokens(&self) -> bool {
        self.payoff.is_timing_plain_tokens()
    }
}

fn fatal(description: &'static str) -> InferenceEngineError {
    text_generation::engine_errors::fatal_engine_error(description)
}

/// Asks the forward about to run to keep the drafter's taps. The row limit
/// stops the taps growing past the most rows any drafter reads.
fn request_drafter_taps(model: &Qwen3_5Model, draft_runtime: &Qwen3_5SpeculativeDraftRuntime) {
    let drafter_configuration = &draft_runtime.drafter_configuration;
    let row_limit = drafter_configuration
        .context_row_limit()
        .and_then(|context_row_limit| usize::try_from(context_row_limit).ok())
        .map_or(STREAMED_DRAFT_TAP_ROW_LIMIT, |context_row_limit| {
            context_row_limit.min(STREAMED_DRAFT_TAP_ROW_LIMIT)
        });
    let capture_tap_layer_ids = capture_tap_layer_ids(model.config(), drafter_configuration);
    model.begin_draft_tap_capture(&capture_tap_layer_ids, row_limit);
}

fn is_timing_plain_tokens(active_request: &Qwen3_5EngineRequest) -> bool {
    match active_request.engine_extension.draft_tree_drafting.as_ref() {
        Some(drafting) => drafting.payoff.is_timing_plain_tokens(),
        None => false,
    }
}

/// Once a reply writes plain tokens for good, no later round will read the
/// drafter's rows, so its session is replaced by a fresh one. A reply that
/// only times a plain token keeps its rows, since its rounds resume.
fn release_drafter_rows_if_plain_tokens_are_for_good(
    model: &Qwen3_5Model,
    drafting: &mut DraftTreeReplyDrafting,
    keyed_seed: u64,
) {
    if !drafting.payoff.writes_plain_tokens_for_good() {
        return;
    }
    tracing::info!(
        break_even_tokens_a_round = ?model.reply_measurement.draft_round_costs.break_even_tokens_a_round(),
        "the reply's draft rounds decided too few tokens to pay; it goes on plain"
    );
    drafting.session = DraftSession::new(keyed_seed);
}

impl Qwen3_5EngineState {
    /// Before a stretch of the prompt is read: when a drafter is hosted and
    /// the request's settings let rounds stand in for plain steps, opens
    /// the reply's drafting and asks the read to keep the drafter's taps.
    pub(in crate::qwen3_5_text::inference_execution) fn begin_draft_taps_for_prompt_stretch(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
    ) {
        let Ok(model) = self.core.loaded_model() else {
            return;
        };
        let Some(draft_runtime) = model.optional_accelerators.draft_runtime.as_deref() else {
            return;
        };
        let is_held_back_by_a_contract = model
            .reply_measurement
            .writes_replies_without_the_hosted_drafter
            .get();
        if is_held_back_by_a_contract || !request_can_draft(active_request) {
            return;
        }
        let opens_the_reply_s_drafting = active_request
            .engine_extension
            .draft_tree_drafting
            .is_none();
        if opens_the_reply_s_drafting
            && !model
                .reply_measurement
                .draft_round_costs
                .should_a_reply_try_rounds()
        {
            return;
        }
        if opens_the_reply_s_drafting {
            let context_copy = ContextCopyProposer::for_request(model, active_request);
            let mut session = DraftSession::new(
                target_token_choice_for(&active_request.sampling_strategy).keyed_seed,
            );
            if let Some(draft_vocabulary) =
                model.base.optional_accelerators.draft_vocabulary.as_deref()
            {
                session.configure_dynamic_shortlist(
                    std::sync::Arc::clone(&draft_vocabulary.static_lookup),
                    &active_request.input_token_ids,
                );
            }
            active_request.engine_extension.draft_tree_drafting = Some(DraftTreeReplyDrafting {
                session,
                emission_queue: VecDeque::new(),
                payoff: DraftRoundPayoff::default(),
                tokens_decided_by_the_last_step: 0,
                context_copy,
                dense_block_widener: DenseBlockWidener::new(),
                has_indexed_first_reply_token: false,
            });
        }
        request_drafter_taps(model, draft_runtime);
    }

    /// After a stretch of the prompt was read: hands the taps it kept to
    /// the reply's drafter. A stretch that kept none, or whose taps could
    /// not be handed on, ends the reply's drafting: it is then written one
    /// token a forward, which is slower and never wrong, so reading the
    /// prompt does not fail for it.
    pub(in crate::qwen3_5_text::inference_execution) fn hand_prompt_stretch_taps_to_the_drafter(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
    ) {
        if active_request
            .engine_extension
            .draft_tree_drafting
            .is_none()
        {
            return;
        }
        self.hand_captured_taps_to_the_drafter(active_request);
    }

    /// Before a plain token of a reply whose rounds are being timed: asks
    /// its forward for the drafter's taps, so the rounds resume with a row
    /// for every token. Plain tokens of a reply that is not timing keep none.
    pub(in crate::qwen3_5_text::inference_execution) fn begin_taps_for_a_timing_plain_token(
        &self,
        active_request: &Qwen3_5EngineRequest,
    ) {
        if !is_timing_plain_tokens(active_request) {
            return;
        }
        let Ok(model) = self.core.loaded_model() else {
            return;
        };
        let Some(draft_runtime) = model.optional_accelerators.draft_runtime.as_deref() else {
            return;
        };
        request_drafter_taps(model, draft_runtime);
    }

    /// After a timing plain token's forward: hands the tap row it kept to
    /// the drafter, so the rounds that resume see every token's row.
    pub(in crate::qwen3_5_text::inference_execution) fn hand_taps_of_a_timing_plain_token_to_the_drafter(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
    ) {
        if !is_timing_plain_tokens(active_request) {
            return;
        }
        self.hand_captured_taps_to_the_drafter(active_request);
    }

    /// Takes the taps the last forward kept and appends them to the reply's
    /// drafter. Failing to hand them on ends the reply's drafting, so a reply
    /// without taps is written plain, never with a gap in the drafter's rows.
    fn hand_captured_taps_to_the_drafter(&self, active_request: &mut Qwen3_5EngineRequest) {
        if let Err(tap_error) = self.append_captured_taps(active_request) {
            tracing::warn!(%tap_error, "the drafter could not be given a reply's rows");
            active_request.engine_extension.draft_tree_drafting = None;
        }
    }

    fn append_captured_taps(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
    ) -> Result<(), InferenceEngineError> {
        let model = self.core.loaded_model()?;
        let draft_runtime = model
            .optional_accelerators
            .draft_runtime
            .as_deref()
            .ok_or_else(|| fatal("a reply opened drafting without a hosted drafter"))?;
        let Some((first_position, tap_rows)) = model.take_draft_taps()? else {
            active_request.engine_extension.draft_tree_drafting = None;
            return Ok(());
        };
        let Some(drafting) = active_request.engine_extension.draft_tree_drafting.as_mut() else {
            return Ok(());
        };
        drafting.session.append_tap_rows(
            model,
            draft_runtime.drafter_configuration.context_row_limit(),
            &tap_rows,
            first_position,
        )?;
        drafting.session.evaluate_pending_tap_rows(model)?;
        Ok(())
    }

    /// A drafted step when the reply drafts with a hosted drafter and this
    /// step allows it; `None` hands the step on.
    pub(in crate::qwen3_5_text::inference_execution) fn advance_draft_tree_generation_if_admitted(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        forced_thinking_transition_token_id: Option<u32>,
    ) -> Result<Option<ActiveRequestAdvance>, InferenceEngineError> {
        let Some(drafting) = active_request.engine_extension.draft_tree_drafting.as_mut() else {
            return Ok(None);
        };
        if drafting.emission_queue.len() > 1 {
            let queued_token_id = drafting
                .emission_queue
                .pop_front()
                .ok_or_else(|| fatal("a drafted reply had no queued token to emit"))?;
            return self
                .emit_drafted_token(active_request, queued_token_id)
                .map(Some);
        }
        let has_pending_tap_rows = drafting.session.has_pending_tap_rows();
        let keeps_its_place_in_the_step = drafting.payoff.has_stopped_rounds()
            || self.draft_tree_step_is_admitted(
                active_request,
                forced_thinking_transition_token_id,
                has_pending_tap_rows,
            );
        if !keeps_its_place_in_the_step {
            return self
                .leave_draft_tree_drafting(active_request)
                .map(|()| None);
        }
        match self.next_step_of_the_reply(active_request)? {
            Some(NextReplyStep::Round) => {
                let Some(bonus_token_id) = next_token_to_run(active_request)? else {
                    return Ok(None);
                };
                self.run_draft_tree_round_step(active_request, bonus_token_id)
                    .map(Some)
            }
            Some(NextReplyStep::PlainToken) | None => Ok(None),
        }
    }

    /// Whether a fixed-size draft-tree round may run at this step without
    /// overshooting an active thinking budget or violating request settings.
    fn draft_tree_step_is_admitted(
        &self,
        active_request: &Qwen3_5EngineRequest,
        forced_thinking_transition_token_id: Option<u32>,
        has_pending_tap_rows: bool,
    ) -> bool {
        let tree_node_budget = self
            .core
            .model
            .as_ref()
            .and_then(|model| model.optional_accelerators.draft_runtime.as_deref())
            .map_or(0, |draft_runtime| draft_runtime.tree_options.node_budget);
        let thinking_budget_allows_tree_round = active_request
            .remaining_thinking_tokens_after_next()
            .is_none_or(|remaining_thinking_tokens| remaining_thinking_tokens >= tree_node_budget);
        forced_thinking_transition_token_id.is_none()
            && thinking_budget_allows_tree_round
            && has_pending_tap_rows
            && request_can_draft(active_request)
    }

    /// What the reply's next forward should be, once it has a token to
    /// run; the payoff's count closes the step before it here. When rounds
    /// stop, the token no forward has run becomes the plain step's pending
    /// token. A reply that writes plain tokens for good also releases the
    /// drafter's rows; one that only times a plain token keeps them, since
    /// its rounds resume with the taps its plain tokens keep.
    fn next_step_of_the_reply(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
    ) -> Result<Option<NextReplyStep>, InferenceEngineError> {
        let model = self.core.loaded_model()?;
        let has_a_pending_token = active_request.pending_generated_token.is_some();
        let Some(drafting) = active_request.engine_extension.draft_tree_drafting.as_mut() else {
            return Ok(None);
        };
        if drafting.emission_queue.is_empty() && !has_a_pending_token {
            return Ok(None);
        }
        let closed_step_was_plain = drafting.payoff.has_stopped_rounds();
        let tokens_decided_by_the_last_step = if closed_step_was_plain {
            1
        } else {
            std::mem::take(&mut drafting.tokens_decided_by_the_last_step)
        };
        let next_reply_step = drafting.payoff.next_step(
            std::time::Instant::now(),
            tokens_decided_by_the_last_step,
            &model.reply_measurement.draft_round_costs,
        );
        if next_reply_step == NextReplyStep::PlainToken && !closed_step_was_plain {
            release_drafter_rows_if_plain_tokens_are_for_good(
                model,
                drafting,
                target_token_choice_for(&active_request.sampling_strategy).keyed_seed,
            );
            if let Some(unrun_token_id) = drafting.emission_queue.pop_front() {
                active_request.pending_generated_token =
                    Some(pending_token_array(model, unrun_token_id)?);
            }
        }
        Ok(Some(next_reply_step))
    }

    /// Ends the reply's drafting where the plain step can take over: only
    /// the token no forward has run is left, and it goes back to being the
    /// pending token the plain step reads, emits and runs.
    fn leave_draft_tree_drafting(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
    ) -> Result<(), InferenceEngineError> {
        let Some(mut drafting) = active_request.engine_extension.draft_tree_drafting.take() else {
            return Ok(());
        };
        if let Some(unrun_token_id) = drafting.emission_queue.pop_front() {
            active_request.pending_generated_token = Some(pending_token_array(
                self.core.loaded_model()?,
                unrun_token_id,
            )?);
        }
        Ok(())
    }

    /// Runs one round from `bonus_token_id`, queues what it decided and
    /// emits the bonus token.
    fn run_draft_tree_round_step(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        bonus_token_id: u32,
    ) -> Result<ActiveRequestAdvance, InferenceEngineError> {
        if generated_token_will_be_terminal(
            &self.core.end_of_sequence_token_ids,
            active_request,
            bonus_token_id,
        ) {
            // The reply ends with this token; nothing after it is needed.
            return self.emit_drafted_token(active_request, bonus_token_id);
        }
        let memory_baseline = self.begin_forward_memory_measurement()?;
        let model = self.core.loaded_model()?;
        active_request.reclaim_outgrown_attention_slabs(model.runtime())?;
        let draft_runtime = model
            .optional_accelerators
            .draft_runtime
            .as_deref()
            .ok_or_else(|| fatal("a draft tree round ran without a hosted drafter"))?;
        let mut drafting = active_request
            .engine_extension
            .draft_tree_drafting
            .take()
            .ok_or_else(|| fatal("a draft tree round ran without the reply's drafting"))?;
        let round_outcome = execute_draft_tree_or_copied_round(
            model,
            active_request,
            draft_runtime,
            &mut drafting,
            bonus_token_id,
        )?;
        model
            .reply_measurement
            .stage_tally
            .record_draft_tree_round(&round_outcome.stages);
        // The bonus token is emitted now; the rest wait in the queue, the
        // last of them the target's own next choice, which no forward ran.
        let decided_token_ids = &round_outcome.emitted_token_ids[1..];
        drafting.context_copy.extend_committed(decided_token_ids);
        drafting.session.note_committed_tokens(decided_token_ids);
        active_request.advance_position(decided_token_ids.len())?;
        let forwarded_tokens =
            &round_outcome.emitted_token_ids[..round_outcome.emitted_token_ids.len() - 1];
        active_request.record_committed_tokens_and_maybe_capture_thinking_end(
            forwarded_tokens,
            self.core.think_end_token_id,
            self.core.astro_ssd_prompt_cache.is_some()
                && self
                    .core
                    .chunking
                    .experimental_in_memory_prefix_adoption_enabled,
        );
        drafting
            .emission_queue
            .extend(decided_token_ids.iter().copied());
        drafting.tokens_decided_by_the_last_step = decided_token_ids.len() as u32;
        active_request.engine_extension.draft_tree_drafting = Some(drafting);
        record_drafted_round(
            active_request,
            round_outcome.drafted_token_count,
            round_outcome.accepted_proposal_count,
        );
        self.measure_round_and_emit(
            active_request,
            memory_baseline.active_memory_bytes,
            bonus_token_id,
        )
    }
}

fn execute_draft_tree_or_copied_round(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    draft_runtime: &crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime,
    drafting: &mut DraftTreeReplyDrafting,
    bonus_token_id: u32,
) -> Result<
    crate::qwen3_5_core::draft_tree_decode::draft_tree_round::DraftTreeRoundOutcome,
    InferenceEngineError,
> {
    if !drafting.has_indexed_first_reply_token {
        drafting.context_copy.extend_committed(&[bonus_token_id]);
        drafting.session.note_committed_tokens(&[bonus_token_id]);
        drafting.has_indexed_first_reply_token = true;
    }
    ensure_model_draft_policy(model);
    let (available_headroom_bytes, marginal_bytes_per_extra_row) =
        available_speculative_headroom_bytes(model);
    let (copied_chain, copy_match_length) = propose_headroom_capped_context_copy(
        model,
        &mut drafting.context_copy,
        ContextCopyProposer::remaining_draft_budget(active_request)
            .min(maximum_copied_nodes_for_tree_target(model)),
        available_headroom_bytes,
        marginal_bytes_per_extra_row,
        true,
    );
    let dense_block_row_limit = (model.config.expert_count() == 0)
        .then(|| drafting.dense_block_widener.current_block_rows());
    let used_copied_chain = !copied_chain.is_empty();
    let logit_constraints = build_sequential_logit_constraints(active_request);
    let target_token_choice =
        verification_token_choice_for_strategy(&active_request.sampling_strategy)
            .ok_or_else(|| fatal("a draft tree round needs a sampling it can reproduce"))?;
    let planned_rows = planned_verify_rows_for_round(
        model,
        draft_runtime,
        used_copied_chain,
        copied_chain.len(),
        dense_block_row_limit,
        available_headroom_bytes,
        marginal_bytes_per_extra_row,
    );
    let round_started_at = std::time::Instant::now();
    model.begin_decode_astro_expert_cache_forward_of_rows(planned_rows);
    let round_outcome = {
        let policy_borrow = model.reply_measurement.draft_policy.borrow();
        let policy_input = policy_borrow.as_ref().map(|policy| DraftRoundPolicyInput {
            policy,
            candidate_widths: candidate_verify_widths_for_model(model),
            available_headroom_bytes,
            marginal_bytes_per_extra_row,
            dense_block_row_limit,
        });
        let round_request = DraftTreeRoundRequest {
            bonus_token_id,
            context_length_tokens: active_request.next_position_tokens,
            target_token_choice,
            renewal_reward_cost_model: None,
            policy_input,
            logit_constraints: logit_constraints.as_ref(),
            copied_chain: used_copied_chain.then_some(copied_chain.as_slice()),
        };
        run_draft_tree_round(
            model,
            &mut active_request.request_decoder_state,
            draft_runtime,
            &mut drafting.session,
            &round_request,
        )
    };
    model.end_decode_astro_expert_cache_forward();
    let round_outcome = round_outcome?;
    observe_completed_draft_tree_round(
        model,
        drafting,
        &round_outcome,
        round_started_at.elapsed().as_secs_f64() * 1_000.0,
        used_copied_chain,
        copy_match_length,
    );
    Ok(round_outcome)
}

fn planned_verify_rows_for_round(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    draft_runtime: &crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime,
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
            policy.headroom_capped_max_rows(available_headroom_bytes, marginal_bytes_per_extra_row)
        });
    base_rows.min(policy_cap).max(1)
}

fn observe_completed_draft_tree_round(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    drafting: &mut DraftTreeReplyDrafting,
    round_outcome: &crate::qwen3_5_core::draft_tree_decode::draft_tree_round::DraftTreeRoundOutcome,
    round_elapsed_ms: f64,
    used_copied_chain: bool,
    copy_match_length: Option<usize>,
) {
    if used_copied_chain {
        observe_context_copy_round_in_policy(
            model,
            &mut drafting.context_copy,
            copy_match_length,
            round_outcome.drafted_token_count,
            round_outcome.accepted_proposal_count,
        );
        return;
    }
    if model.config.expert_count() == 0 {
        let kept_rows = round_outcome.accepted_proposal_count + 1;
        drafting
            .dense_block_widener
            .observe_round(kept_rows, round_outcome.verified_row_count);
    }
    if let Some(policy) = model.reply_measurement.draft_policy.borrow_mut().as_mut() {
        if round_outcome.verified_row_count <= 1 {
            // Exclude drafter latency from the T=1 plain decode scale.
            let verify_only_ms = round_outcome.stages.verify.elapsed.as_secs_f64() * 1_000.0;
            policy.observe_latency(1, verify_only_ms);
        } else {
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
fn maximum_copied_nodes_for_tree_target(model: &crate::qwen3_5_text::model::Qwen3_5Model) -> usize {
    let query_group = query_heads_per_key_value_head(
        model.config.query_head_count(),
        model.config.key_value_head_count(),
    )
    .max(1) as usize;
    let maximum_rows = (128 / query_group).min(16);
    maximum_rows.saturating_sub(1)
}

/// The token the next round starts from: the queue's last, or the one the
/// prompt's read or a plain step left pending; `None` before the reply's
/// first token exists.
fn next_token_to_run(
    active_request: &mut Qwen3_5EngineRequest,
) -> Result<Option<u32>, InferenceEngineError> {
    let queued_token_id = active_request
        .engine_extension
        .draft_tree_drafting
        .as_mut()
        .and_then(|drafting| drafting.emission_queue.pop_front());
    queued_or_pending_token(queued_token_id, active_request)
}
