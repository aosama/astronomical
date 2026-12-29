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
//! A reply stays in rounds while they decide enough tokens to pay for
//! themselves (`draft_round_payoff`); below that it cools down on plain tokens
//! (`64 -> 128 -> 256` steps) and re-probes DFlash2 once the cooldown ends.
//!
//! A reply drafts only when the drafter has rows to read. The taps are
//! captured while the prompt is read; a prompt restored whole from the
//! `astro_ssd_prompt_cache` leaves none, and that reply is written one
//! token a forward.

use std::collections::VecDeque;

use engine_core::speculative_decoding::draft_policy::DenseBlockWidener;
use ipc_protocol::DraftingSkipReason;
use text_generation::generation_loop::decode_step::ActiveRequestAdvance;
use text_generation::generation_loop::generated_token_emission::generated_token_will_be_terminal;

use crate::InferenceEngineError;
use crate::qwen3_5_core::draft_tree_decode::draft_tree_round::{
    DraftRoundPolicyInput, DraftSession, DraftTreeRoundRequest, capture_tap_layer_ids,
    run_draft_tree_round,
};
use crate::qwen3_5_core::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use crate::qwen3_5_core::draft_tree_decode::speculation_session_admission::verification_token_choice_for_strategy;
use crate::qwen3_5_text::model::Qwen3_5Model;

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::inference_execution::context_copy_proposer::ContextCopyProposer;
use crate::qwen3_5_text::inference_execution::draft_policy_runtime::{
    available_speculative_headroom_bytes, build_sequential_logit_constraints,
    candidate_verify_widths_for_model, ensure_model_draft_policy,
    maximum_copied_nodes_for_tree_target, observe_completed_draft_tree_round,
    planned_verify_rows_for_round, propose_headroom_capped_context_copy,
};
use crate::qwen3_5_text::inference_execution::draft_round_payoff::{
    DraftRoundPayoff, NextReplyStep,
};
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::inference_execution::mtp_reply_drafting::{
    pending_token_array, queued_or_pending_token, record_drafted_round, request_can_draft,
    target_token_choice_for,
};
use crate::qwen3_5_text::inference_execution::reply_drafting_record::{
    clear_recovered_payoff_stop, record_terminal_skip_reason, record_unadmitted_step_reason,
};

/// The most rows of each tap kept from a prompt for the drafter. Taps are
/// about 50 MB a thousand tokens, held beside a memory limit the model
/// already fills, and a drafter whose context was capped at 2,048 rows kept
/// as many drafts as one with no cap (65.3 and 57.8 against 64.0 and 58.2
/// tokens a second on a first turn and a follow-up).
const STREAMED_DRAFT_TAP_ROW_LIMIT: usize = 4_096;
/// Multi-stretch prompt-tap retention ceiling (`8,192` rows) when DFlash2 has
/// `context_row_limit() == None` (#3641), keeping 5K sinks while bounding 100K+ prompts.
const MAX_MULTI_STRETCH_PROMPT_TAP_ROWS: i32 = (STREAMED_DRAFT_TAP_ROW_LIMIT * 2) as i32;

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
    /// Measured execution duration of the last completed draft round (`draft +
    /// verify + pick + keep`), avoiding queue-drain noise in `DraftRoundCosts`.
    last_round_elapsed: Option<std::time::Duration>,
    /// Zero-GPU indexed suffix + lazy JSON/diff shadow copier that skips
    /// DFlash drafter passes during verbatim, JSON-escaped, or diff copies.
    pub(super) context_copy: ContextCopyProposer,
    /// Adaptive `8 <-> 16` drafter block controller for dense targets (#3173).
    pub(super) dense_block_widener: DenseBlockWidener,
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

    /// True while DFlash2 is currently in a bounded plain-decode cooldown.
    pub(in crate::qwen3_5_text::inference_execution) fn is_cooling_down(&self) -> bool {
        self.payoff.is_cooling_down()
    }

    /// True while DFlash2 stepped aside for plain-token timing or a bounded
    /// plain-decode cooldown. Callers must let the plain 1-token step run
    /// rather than falling through to MTP (which would both hijack the reply
    /// and poison `plain_token_milliseconds` with a queued-token pop).
    pub(in crate::qwen3_5_text::inference_execution) fn is_paused_for_plain_tokens(&self) -> bool {
        self.payoff.has_stopped_rounds()
    }
}

fn fatal(description: &'static str) -> InferenceEngineError {
    text_generation::engine_errors::fatal_engine_error(description)
}

pub(super) fn effective_multi_stretch_prompt_tap_limit(configured: Option<i32>) -> i32 {
    match configured {
        Some(limit) if limit > 0 => limit.min(MAX_MULTI_STRETCH_PROMPT_TAP_ROWS),
        _ => MAX_MULTI_STRETCH_PROMPT_TAP_ROWS,
    }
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

fn should_capture_plain_token_taps(active_request: &Qwen3_5EngineRequest) -> bool {
    match active_request.engine_extension.draft_tree_drafting.as_ref() {
        Some(drafting) => drafting.payoff.should_capture_plain_token_taps(),
        None => false,
    }
}

fn pause_drafting_for_plain_token(
    model: &Qwen3_5Model,
    drafting: &mut DraftTreeReplyDrafting,
    active_request: &mut Qwen3_5EngineRequest,
) -> Result<(), InferenceEngineError> {
    handle_entered_plain_cooldown(model, drafting);
    if drafting.payoff.is_cooling_down() {
        active_request.engine_extension.drafting_skip_reason = Some(DraftingSkipReason::PayoffStop);
    }
    if let Some(unrun_token_id) = drafting.emission_queue.pop_front() {
        active_request.pending_generated_token = Some(pending_token_array(model, unrun_token_id)?);
    }
    Ok(())
}

/// Logs entering a plain-decode cooldown and drops drafter context slabs on
/// longer cooldowns (`> COOLDOWN_TAP_WARMUP_TOKENS`) while preserving the
/// dynamic shortlist so vocabulary memory survives when drafting resumes.
fn handle_entered_plain_cooldown(model: &Qwen3_5Model, drafting: &mut DraftTreeReplyDrafting) {
    if !drafting.payoff.is_cooling_down() {
        return;
    }
    tracing::info!(
        break_even_tokens_a_round = ?model.reply_measurement.draft_round_costs.break_even_tokens_a_round(),
        "the reply's draft rounds decided too few tokens to pay; cooling down on plain tokens before re-probing"
    );
    if drafting
        .payoff
        .should_release_drafter_context_for_cooldown()
    {
        drafting
            .session
            .clear_pending_and_context_preserving_shortlist();
    }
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
            if let Some(load_skip_reason) = model.base.optional_accelerators.draft_load_skip_reason
            {
                active_request.engine_extension.drafting_skip_reason = Some(load_skip_reason);
            }
            return;
        };
        let is_held_back_by_a_contract = model
            .reply_measurement
            .writes_replies_without_the_hosted_drafter
            .get();
        if is_held_back_by_a_contract {
            active_request.engine_extension.drafting_skip_reason =
                Some(DraftingSkipReason::DisabledForRequest);
            return;
        }
        if !request_can_draft(active_request) {
            active_request.engine_extension.drafting_skip_reason =
                Some(DraftingSkipReason::RequestSettings);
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
            active_request.engine_extension.drafting_skip_reason =
                Some(DraftingSkipReason::BreakEvenSkip);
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
                last_round_elapsed: None,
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

    /// Before a plain token of a reply whose rounds are paused (timing a plain
    /// token or warming up taps before resuming after cooldown): asks its
    /// forward for the drafter's taps so resuming rounds see contiguous rows.
    pub(in crate::qwen3_5_text::inference_execution) fn begin_taps_for_a_paused_plain_token(
        &self,
        active_request: &Qwen3_5EngineRequest,
    ) {
        if !should_capture_plain_token_taps(active_request) {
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

    /// After a plain token while drafting is paused: keeps `context_copy` and
    /// `dynamic_shortlist` current with the committed token and hands any
    /// captured tap row to the drafter so resuming rounds stay aligned.
    pub(in crate::qwen3_5_text::inference_execution) fn hand_taps_of_a_paused_plain_token_to_the_drafter(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
        committed_token_id: u32,
    ) {
        if let Some(drafting) = active_request.engine_extension.draft_tree_drafting.as_mut()
            && drafting.payoff.has_stopped_rounds()
        {
            drafting
                .context_copy
                .extend_committed(&[committed_token_id]);
            drafting
                .session
                .note_committed_tokens(&[committed_token_id]);
        }
        if !should_capture_plain_token_taps(active_request) {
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
            active_request.engine_extension.drafting_skip_reason =
                Some(DraftingSkipReason::NoPromptTaps);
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
            active_request.engine_extension.drafting_skip_reason =
                Some(DraftingSkipReason::NoPromptTaps);
            active_request.engine_extension.draft_tree_drafting = None;
            return Ok(());
        };
        let Some(drafting) = active_request.engine_extension.draft_tree_drafting.as_mut() else {
            return Ok(());
        };
        drafting.session.append_tap_rows(
            model,
            Some(effective_multi_stretch_prompt_tap_limit(
                draft_runtime.drafter_configuration.context_row_limit(),
            )),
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
            record_unadmitted_step_reason(active_request, has_pending_tap_rows);
            return self
                .leave_draft_tree_drafting(active_request)
                .map(|()| None);
        }
        match self.next_step_of_the_reply(active_request)? {
            Some(NextReplyStep::Round) => {
                // Re-check admission when resuming from a plain pause so a
                // forced thinking transition or missing tap window falls back
                // cleanly instead of launching an unadmitted tree round.
                let has_taps_after_settle = active_request
                    .engine_extension
                    .draft_tree_drafting
                    .as_ref()
                    .is_some_and(|drafting| drafting.session.has_pending_tap_rows());
                if !self.draft_tree_step_is_admitted(
                    active_request,
                    forced_thinking_transition_token_id,
                    has_taps_after_settle,
                ) {
                    record_unadmitted_step_reason(active_request, has_taps_after_settle);
                    return self
                        .leave_draft_tree_drafting(active_request)
                        .map(|()| None);
                }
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
    /// pause (for plain-token timing or a bounded cooldown), the token no
    /// forward has run becomes the plain step's pending token. Longer
    /// cooldowns release drafter KV slabs while preserving `dynamic_shortlist`
    /// and re-capture trailing warmup taps before rounds resume.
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
        let (tokens_decided_by_the_last_step, measured_step_elapsed) = if closed_step_was_plain {
            drafting.last_round_elapsed = None;
            (1, None)
        } else {
            (
                std::mem::take(&mut drafting.tokens_decided_by_the_last_step),
                drafting.last_round_elapsed.take(),
            )
        };
        let next_reply_step = drafting.payoff.next_step(
            std::time::Instant::now(),
            tokens_decided_by_the_last_step,
            measured_step_elapsed,
            &model.reply_measurement.draft_round_costs,
        );
        if next_reply_step == NextReplyStep::PlainToken && !closed_step_was_plain {
            let mut paused_drafting = active_request
                .engine_extension
                .draft_tree_drafting
                .take()
                .ok_or_else(|| fatal("a drafted reply lost its state while pausing"))?;
            let pause_result =
                pause_drafting_for_plain_token(model, &mut paused_drafting, active_request);
            active_request.engine_extension.draft_tree_drafting = Some(paused_drafting);
            pause_result?;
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
            record_terminal_skip_reason(active_request);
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
        drafting.last_round_elapsed = Some(round_outcome.stages.total_elapsed());
        active_request.engine_extension.draft_tree_drafting = Some(drafting);
        clear_recovered_payoff_stop(active_request);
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
        &mut drafting.context_copy,
        &mut drafting.dense_block_widener,
        &round_outcome,
        round_started_at.elapsed().as_secs_f64() * 1_000.0,
        used_copied_chain,
        copy_match_length,
    );
    Ok(round_outcome)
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

#[cfg(test)]
#[path = "draft_tree_reply_drafting_tests.rs"]
mod draft_tree_reply_drafting_tests;
