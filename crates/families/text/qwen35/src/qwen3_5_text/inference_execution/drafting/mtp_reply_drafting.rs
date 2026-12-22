//! Writing a reply with the model's multi-token-prediction head: the
//! engine's drafted decode step.
//!
//! A round decides several reply tokens at once, and the decode step emits
//! one token a call, so the tokens a round decided wait in a queue. Every
//! queued token but the last has already run through the target; emitting
//! one is bookkeeping. The last is the target's own next choice, which no
//! forward has run yet: reaching it emits it and starts the next round,
//! whose verify forward runs it. The queue therefore never empties while
//! the reply drafts, and a reply that drafts never falls through to the
//! plain step with a token the target has not seen at the right position.
//!
//! Drafting starts from the reply token the plain step left pending, with
//! one forward that keeps the target's lanes for the head, and steps aside
//! only for a forced thinking transition (structured replies, repetition
//! penalties, and post-prefill image chats are verified sequentially, #3173).

use std::collections::VecDeque;

use text_generation::generation_loop::decode_step::ActiveRequestAdvance;
use text_generation::generation_loop::generated_token_emission::{
    build_generated_token_emission, generated_token_will_be_terminal,
    synchronize_generated_token_id,
};

use crate::qwen3_5_text::model::mtp_drafting::{
    MtpDraftingSession, MtpRoundStart, TargetTokenChoice, TopKTopPSampling,
};
use crate::{InferenceEngineError, TextSamplingStrategy};

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::inference_execution::adaptive_mtp_depth::AdaptiveMtpDepthController;
use crate::qwen3_5_text::inference_execution::completed_forward_memory::measure_completed_reply_forward;
use crate::qwen3_5_text::inference_execution::context_copy_proposer::{
    ContextCopyProposer, MAXIMUM_WIDE_COPY_TOKENS,
};
use crate::qwen3_5_text::inference_execution::draft_policy_runtime::{
    available_speculative_headroom_bytes, build_sequential_logit_constraints,
    ensure_model_draft_policy, observe_context_copy_round_in_policy,
    propose_headroom_capped_context_copy,
};
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;

/// One reply's drafting.
pub(in crate::qwen3_5_text) struct MtpReplyDrafting {
    /// `None` until the first forward that keeps the target's lanes, or while
    /// MTP is parked in favour of ordinary 1-token decode.
    session: Option<MtpDraftingSession>,
    /// Reply tokens decided and not yet emitted; the last has not run
    /// through the target.
    emission_queue: VecDeque<u32>,
    target_token_choice: TargetTokenChoice,
    adaptive_depth: AdaptiveMtpDepthController,
    context_copy: ContextCopyProposer,
    has_indexed_first_reply_token: bool,
}

impl MtpReplyDrafting {
    /// Reply tokens decided and not yet emitted.
    pub(in crate::qwen3_5_text::inference_execution) fn undelivered_token_count(&self) -> usize {
        self.emission_queue.len()
    }
}

/// The request's sampling as the verify forward reproduces it.
pub(in crate::qwen3_5_text::inference_execution) fn target_token_choice_for(
    sampling_strategy: &TextSamplingStrategy,
) -> TargetTokenChoice {
    match sampling_strategy {
        TextSamplingStrategy::HighestLogit => TargetTokenChoice::highest_scoring(),
        TextSamplingStrategy::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
            seed,
        } => TargetTokenChoice {
            sampling: Some(TopKTopPSampling {
                temperature_thousandths: *temperature_thousandths,
                top_k: *top_k,
                top_p_thousandths: *top_p_thousandths,
            }),
            keyed_seed: crate::qwen3_5_core::text::resolve_sampling_seed(
                *seed,
                crate::sampling_seed::current_time_millis_since_unix_epoch,
            ),
        },
    }
}

impl Qwen3_5EngineState {
    /// A drafted step when the engine drafts and this step allows it;
    /// `None` hands the step to the plain path.
    pub(in crate::qwen3_5_text::inference_execution) fn advance_mtp_drafted_generation_if_admitted(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        forced_thinking_transition_token_id: Option<u32>,
    ) -> Result<Option<ActiveRequestAdvance>, InferenceEngineError> {
        let maximum_draft_count = self.mtp_maximum_draft_count();
        if maximum_draft_count == 0 {
            return Ok(None);
        }
        let committed_tokens_are_queued = active_request
            .engine_extension
            .mtp_reply_drafting
            .as_ref()
            .is_some_and(|drafting| drafting.emission_queue.len() > 1);
        if committed_tokens_are_queued {
            return self.emit_queued_mtp_token(active_request).map(Some);
        }
        if forced_thinking_transition_token_id.is_some()
            || !request_can_draft(active_request)
            || active_request.remaining_thinking_tokens_after_next() == Some(0)
        {
            // Only the token no forward has run is left, so the plain step
            // can take over at this position; drafting starts again from
            // the token it leaves pending once forcing ends.
            self.leave_mtp_reply_drafting(
                active_request,
                forced_thinking_transition_token_id.is_some(),
            )?;
            return Ok(None);
        }
        let Some(last_chosen_token_id) = next_token_to_run(active_request)? else {
            return Ok(None);
        };
        self.run_mtp_step(active_request, last_chosen_token_id, maximum_draft_count)
            .map(Some)
    }

    /// Ends MTP drafting where the plain decode step can take over. When no
    /// forced thinking token is replacing the next step, any unrun bonus token
    /// in the queue is handed back as `pending_generated_token` so it is not
    /// lost.
    fn leave_mtp_reply_drafting(
        &self,
        active_request: &mut Qwen3_5EngineRequest,
        is_forcing_thinking_transition: bool,
    ) -> Result<(), InferenceEngineError> {
        let Some(mut drafting) = active_request.engine_extension.mtp_reply_drafting.take() else {
            return Ok(());
        };
        if !is_forcing_thinking_transition
            && let Some(unrun_token_id) = drafting.emission_queue.pop_front()
        {
            active_request.pending_generated_token = Some(pending_token_array(
                self.core.loaded_model()?,
                unrun_token_id,
            )?);
        }
        Ok(())
    }

    /// The most tokens a round drafts: the configured count, or the head's
    /// own, when the loaded model ships a head; otherwise zero.
    fn mtp_maximum_draft_count(&self) -> usize {
        self.core
            .model
            .as_ref()
            .map_or(0, |model| model.mtp_draft_token_count() as usize)
    }

    /// Emits the next queued token, which already ran through the target.
    fn emit_queued_mtp_token(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
    ) -> Result<ActiveRequestAdvance, InferenceEngineError> {
        let queued_token_id = active_request
            .engine_extension
            .mtp_reply_drafting
            .as_mut()
            .and_then(|drafting| drafting.emission_queue.pop_front())
            .ok_or_else(|| {
                text_generation::engine_errors::fatal_engine_error(
                    "a drafted reply had no queued token to emit",
                )
            })?;
        self.emit_drafted_token(active_request, queued_token_id)
    }

    pub(in crate::qwen3_5_text::inference_execution) fn emit_drafted_token(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        reply_token_id: u32,
    ) -> Result<ActiveRequestAdvance, InferenceEngineError> {
        if active_request.repetition_penalty_thousandths != 1_000 {
            active_request.observe_penalized_token_id(reply_token_id);
        }
        Ok(build_generated_token_emission(
            self.core.loaded_model()?,
            &self.core.end_of_sequence_token_ids,
            active_request,
            reply_token_id,
            None,
        )?
        .into_active_request_advance())
    }

    /// Measures the memory the round's forward left, then emits the token
    /// that started the round: the end of a drafted step, whoever drafted.
    pub(in crate::qwen3_5_text::inference_execution) fn measure_round_and_emit(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        active_memory_bytes_before_round: usize,
        round_first_token_id: u32,
    ) -> Result<ActiveRequestAdvance, InferenceEngineError> {
        measure_completed_reply_forward(
            self.core.loaded_model()?,
            active_request,
            active_memory_bytes_before_round,
        )?;
        self.emit_drafted_token(active_request, round_first_token_id)
    }

    /// Runs `last_chosen_token_id` through the target, with drafts after it
    /// once the head has lanes to start from, queues what the forward
    /// decided, and emits the token.
    fn run_mtp_step(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        last_chosen_token_id: u32,
        maximum_draft_count: usize,
    ) -> Result<ActiveRequestAdvance, InferenceEngineError> {
        if generated_token_will_be_terminal(
            &self.core.end_of_sequence_token_ids,
            active_request,
            last_chosen_token_id,
        ) {
            // The reply ends with this token; nothing after it is needed.
            return self.emit_drafted_token(active_request, last_chosen_token_id);
        }
        let memory_baseline = self.begin_forward_memory_measurement()?;
        let model = self.core.loaded_model()?;
        active_request.reclaim_outgrown_attention_slabs(model.runtime())?;
        let mut drafting = active_request
            .engine_extension
            .mtp_reply_drafting
            .take()
            .unwrap_or_else(|| new_mtp_reply_drafting(model, active_request, maximum_draft_count));
        let decided_token_ids =
            run_target_step(model, active_request, &mut drafting, last_chosen_token_id)?;
        active_request.advance_position(decided_token_ids.len())?;
        let mut forwarded_tokens = Vec::with_capacity(decided_token_ids.len());
        if !decided_token_ids.is_empty() {
            forwarded_tokens.push(last_chosen_token_id);
            forwarded_tokens.extend_from_slice(&decided_token_ids[..decided_token_ids.len() - 1]);
        }
        active_request.record_committed_tokens_and_maybe_capture_thinking_end(
            &forwarded_tokens,
            self.core.think_end_token_id,
            self.core
                .chunking
                .experimental_in_memory_prefix_adoption_enabled,
        );
        drafting.emission_queue.extend(decided_token_ids);
        active_request.engine_extension.mtp_reply_drafting = Some(drafting);
        self.measure_round_and_emit(
            active_request,
            memory_baseline.active_memory_bytes,
            last_chosen_token_id,
        )
    }
}

/// Counts one drafted round, whichever drafter proposed it.
pub(in crate::qwen3_5_text::inference_execution) fn record_drafted_round(
    active_request: &mut Qwen3_5EngineRequest,
    drafted_token_count: usize,
    accepted_draft_count: usize,
) {
    let attribution = &mut active_request.performance_attribution;
    attribution.record_counter(crate::PerformanceCounter::SpeculativeRoundCount, 1);
    attribution.record_counter(
        crate::PerformanceCounter::SpeculativeProposedTokenCount,
        drafted_token_count as u64,
    );
    attribution.record_counter(
        crate::PerformanceCounter::SpeculativeAcceptedTokenCount,
        accepted_draft_count as u64,
    );
    active_request
        .engine_extension
        .drafting_statistics
        .record_round(
            u32::try_from(drafted_token_count).unwrap_or(u32::MAX),
            u32::try_from(accepted_draft_count).unwrap_or(u32::MAX),
        );
}

/// The token a round starts from: the one taken from the reply's queue,
/// or else the one the prompt's read or a plain step left pending, read
/// from the device once; `None` before the reply's first token exists.
pub(in crate::qwen3_5_text::inference_execution) fn queued_or_pending_token(
    queued_token_id: Option<u32>,
    active_request: &mut Qwen3_5EngineRequest,
) -> Result<Option<u32>, InferenceEngineError> {
    if queued_token_id.is_some() {
        return Ok(queued_token_id);
    }
    let Some(pending_generated_token) = active_request.pending_generated_token.take() else {
        return Ok(None);
    };
    synchronize_generated_token_id(active_request, &pending_generated_token).map(Some)
}

/// A decided token as the plain step expects its pending token: `[1, 1]`.
pub(in crate::qwen3_5_text::inference_execution) fn pending_token_array(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    token_id: u32,
) -> Result<mlx_bridge::MlxArray, InferenceEngineError> {
    model
        .runtime()
        .array_from_u32(&[token_id], &[1, 1])
        .map_err(text_generation::engine_errors::fatal_runtime_error)
}

/// Whether the request's own settings let a round stand in for plain steps.
///
/// Structured generation, non-neutral repetition penalties (verified via exact
/// sequential prefix masking/penalization), and post-prefill multimodal chats
/// are all eligible (#3173); only forced thinking transitions step aside.
pub(in crate::qwen3_5_text::inference_execution) fn request_can_draft(
    active_request: &Qwen3_5EngineRequest,
) -> bool {
    !active_request.is_forcing_thinking_transition()
}

/// The token the next forward runs: the queue's last, or the one the plain
/// step left pending; `None` before the reply's first token exists.
fn next_token_to_run(
    active_request: &mut Qwen3_5EngineRequest,
) -> Result<Option<u32>, InferenceEngineError> {
    let queued_token_id = active_request
        .engine_extension
        .mtp_reply_drafting
        .as_mut()
        .and_then(|drafting| drafting.emission_queue.pop_front());
    queued_or_pending_token(queued_token_id, active_request)
}

fn new_mtp_reply_drafting(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &Qwen3_5EngineRequest,
    fallback_draft_count: usize,
) -> MtpReplyDrafting {
    let mut adaptive_depth = match model.mtp_adaptive_depth_bounds() {
        Some((initial_depth, maximum_depth, true)) => {
            AdaptiveMtpDepthController::fixed(initial_depth.max(maximum_depth))
        }
        Some((initial_depth, maximum_depth, false)) => {
            AdaptiveMtpDepthController::adaptive(initial_depth, maximum_depth)
        }
        None => AdaptiveMtpDepthController::fixed(fallback_draft_count),
    };
    if let Some(latency_seed) = model
        .reply_measurement
        .mtp_depth_latency_seed
        .borrow()
        .as_ref()
    {
        adaptive_depth.apply_latency_seed(latency_seed);
    }
    let context_copy = ContextCopyProposer::for_request(model, active_request);
    MtpReplyDrafting {
        session: None,
        emission_queue: VecDeque::new(),
        target_token_choice: target_token_choice_for(&active_request.sampling_strategy),
        adaptive_depth,
        context_copy,
        has_indexed_first_reply_token: false,
    }
}

/// One target forward from `last_chosen_token_id`: runs ordinary 1-token decode
/// while parked, initializes the head session on first entry, prefers zero-cost
/// context-copy proposals when the tail repeats earlier context, and otherwise
/// runs an adaptive-depth MTP round.
fn run_target_step(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    drafting: &mut MtpReplyDrafting,
    last_chosen_token_id: u32,
) -> Result<Vec<u32>, InferenceEngineError> {
    if drafting.adaptive_depth.is_parked() {
        return run_parked_ordinary_step(model, active_request, drafting, last_chosen_token_id);
    }
    if drafting.session.is_none() || drafting.adaptive_depth.should_refresh_ordinary_baseline() {
        return run_initial_mtp_session_step(model, active_request, drafting, last_chosen_token_id);
    }
    let remaining_after_current = ContextCopyProposer::remaining_draft_budget(active_request);
    ensure_model_draft_policy(model);
    let (available_headroom_bytes, marginal_bytes_per_extra_row) =
        available_speculative_headroom_bytes(model);
    let (copied_draft_ids, copy_match_length) = propose_headroom_capped_context_copy(
        model,
        &mut drafting.context_copy,
        remaining_after_current.min(MAXIMUM_WIDE_COPY_TOKENS),
        available_headroom_bytes,
        marginal_bytes_per_extra_row,
        false,
    );
    if !copied_draft_ids.is_empty() {
        return run_context_copy_round(
            model,
            active_request,
            drafting,
            last_chosen_token_id,
            &copied_draft_ids,
            copy_match_length,
        );
    }
    run_adaptive_mtp_round(model, active_request, drafting, last_chosen_token_id)
}

fn run_one_ordinary_target_step(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    target_token_choice: TargetTokenChoice,
    last_chosen_token_id: u32,
) -> Result<(mlx_bridge::MlxArray, Vec<u32>, f64), InferenceEngineError> {
    let starting_position_tokens = active_request.next_position_tokens;
    let started_at = std::time::Instant::now();
    model.begin_decode_astro_expert_cache_forward_of_rows(1);
    let step_result = model.forward_chunk_with_pre_final_normalization_hidden_states(
        &[last_chosen_token_id],
        starting_position_tokens,
        &mut active_request.request_decoder_state,
    );
    model.end_decode_astro_expert_cache_forward();
    let target_forward_output = step_result?;
    let lanes = target_forward_output
        .pre_final_normalization_hidden_states()
        .retain()
        .map_err(crate::TextExecutionError::from)?;
    let row_logits = model.drafted_row_logits(&lanes)?;
    let next_token_ids = if let Some(mut constraints) =
        build_sequential_logit_constraints(active_request)
    {
        model
            .runtime()
            .evaluate_arrays(&[&row_logits])
            .map_err(crate::TextExecutionError::from)?;
        let single_row = engine_core::speculative_decoding::tree_rows::TreeRows::from_linear_chain(
            last_chosen_token_id,
            &[],
        );
        let kept = constraints.verify_tree_rows_from_mlx_logits(
            model.runtime(),
            &single_row,
            starting_position_tokens as i32,
            &row_logits,
            target_token_choice.to_verification_token_choice(),
            target_token_choice.keyed_seed,
        )?;
        vec![kept.next_token_id]
    } else {
        model.target_token_picks(&row_logits, starting_position_tokens, target_token_choice)?
    };
    let elapsed_milliseconds = started_at.elapsed().as_secs_f64() * 1_000.0;
    Ok((lanes, next_token_ids, elapsed_milliseconds))
}

fn run_parked_ordinary_step(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    drafting: &mut MtpReplyDrafting,
    last_chosen_token_id: u32,
) -> Result<Vec<u32>, InferenceEngineError> {
    let (_, next_token_ids, elapsed_milliseconds) = run_one_ordinary_target_step(
        model,
        active_request,
        drafting.target_token_choice,
        last_chosen_token_id,
    )?;
    drafting
        .adaptive_depth
        .observe_ordinary_step(elapsed_milliseconds);
    if let Some(policy) = model.reply_measurement.draft_policy.borrow_mut().as_mut() {
        policy.observe_latency(1, elapsed_milliseconds);
    }
    drafting.context_copy.extend_committed(&next_token_ids);
    Ok(next_token_ids)
}

fn run_initial_mtp_session_step(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    drafting: &mut MtpReplyDrafting,
    last_chosen_token_id: u32,
) -> Result<Vec<u32>, InferenceEngineError> {
    let (lanes, next_token_ids, ordinary_step_milliseconds) = run_one_ordinary_target_step(
        model,
        active_request,
        drafting.target_token_choice,
        last_chosen_token_id,
    )?;
    drafting
        .adaptive_depth
        .observe_ordinary_step(ordinary_step_milliseconds);
    if let Some(policy) = model.reply_measurement.draft_policy.borrow_mut().as_mut() {
        policy.observe_latency(1, ordinary_step_milliseconds);
    }
    drafting.session = Some(model.begin_mtp_drafting(
        &[last_chosen_token_id],
        &lanes,
        next_token_ids[0],
        drafting.target_token_choice,
        &mut active_request.performance_attribution,
    )?);
    if !drafting.has_indexed_first_reply_token {
        drafting
            .context_copy
            .extend_committed(&[last_chosen_token_id, next_token_ids[0]]);
        drafting.has_indexed_first_reply_token = true;
    } else {
        drafting.context_copy.extend_committed(&next_token_ids);
    }
    Ok(next_token_ids)
}

fn run_context_copy_round(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    drafting: &mut MtpReplyDrafting,
    last_chosen_token_id: u32,
    copied_draft_ids: &[u32],
    copy_match_length: Option<usize>,
) -> Result<Vec<u32>, InferenceEngineError> {
    let session = drafting.session.as_mut().ok_or_else(|| {
        text_generation::engine_errors::fatal_engine_error("missing MTP session for context copy")
    })?;
    let starting_position_tokens = active_request.next_position_tokens;
    let logit_constraints = build_sequential_logit_constraints(active_request);
    model.begin_decode_astro_expert_cache_forward_of_rows(copied_draft_ids.len() + 1);
    let round_started_at = std::time::Instant::now();
    let outcome = model.advance_external_draft_round(
        session,
        MtpRoundStart {
            last_chosen_token_id,
            starting_position_tokens,
            maximum_draft_count: copied_draft_ids.len(),
        },
        copied_draft_ids,
        &mut active_request.request_decoder_state,
        drafting.target_token_choice,
        logit_constraints.as_ref(),
        &mut active_request.performance_attribution,
    );
    model.end_decode_astro_expert_cache_forward();
    let round_outcome = outcome?;
    observe_context_copy_round_in_policy(
        model,
        &mut drafting.context_copy,
        copy_match_length,
        round_outcome.drafted_token_count,
        round_outcome.accepted_draft_count,
        round_outcome.drafted_token_count + 1,
        round_started_at.elapsed().as_secs_f64() * 1_000.0,
    );
    Ok(finish_mtp_round(active_request, drafting, round_outcome))
}

fn finish_mtp_round(
    active_request: &mut Qwen3_5EngineRequest,
    drafting: &mut MtpReplyDrafting,
    round_outcome: crate::qwen3_5_text::model::mtp_drafting::MtpRoundOutcome,
) -> Vec<u32> {
    drafting
        .context_copy
        .extend_committed(&round_outcome.reply_token_ids);
    record_drafted_round(
        active_request,
        round_outcome.drafted_token_count,
        round_outcome.accepted_draft_count,
    );
    round_outcome.reply_token_ids
}

fn extend_mtp_draft_with_suffix_chain(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &Qwen3_5EngineRequest,
    drafting: &mut MtpReplyDrafting,
    draft_token_ids: &mut Vec<u32>,
) -> Option<crate::qwen3_5_text::inference_execution::context_copy_proposer::SuffixDraftExtension> {
    let remaining_after_current = ContextCopyProposer::remaining_draft_budget(active_request);
    let max_chain_tokens = if model.supports_wide_context_copy_window() {
        4
    } else {
        3
    };
    let chain_room = remaining_after_current
        .saturating_sub(draft_token_ids.len())
        .min(max_chain_tokens);
    let extension = drafting
        .context_copy
        .propose_after_draft(draft_token_ids, chain_room)?;
    draft_token_ids.extend_from_slice(&extension.tokens);
    Some(extension)
}

fn observe_adaptive_mtp_round_outcome(
    drafting: &mut MtpReplyDrafting,
    mtp_depth: usize,
    accepted_draft_count: usize,
    round_milliseconds: f64,
    chained_extension: Option<
        crate::qwen3_5_text::inference_execution::context_copy_proposer::SuffixDraftExtension,
    >,
) {
    if let Some(extension) = chained_extension {
        // Only grade the suffix extension when every preceding MTP token was
        // accepted so MTP misses do not falsely silence the suffix proposer.
        if accepted_draft_count >= mtp_depth {
            drafting.context_copy.observe_extension(
                extension.source,
                accepted_draft_count - mtp_depth,
                extension.tokens.len(),
            );
        }
        return;
    }
    drafting
        .adaptive_depth
        .observe_mtp_round(mtp_depth, accepted_draft_count, round_milliseconds);
    if drafting.adaptive_depth.should_park() {
        drafting.adaptive_depth.park();
        drafting.session = None;
    }
}

fn run_adaptive_mtp_round(
    model: &crate::qwen3_5_text::model::Qwen3_5Model,
    active_request: &mut Qwen3_5EngineRequest,
    drafting: &mut MtpReplyDrafting,
    last_chosen_token_id: u32,
) -> Result<Vec<u32>, InferenceEngineError> {
    let configured_depth = drafting.adaptive_depth.current_depth();
    let depth = match active_request.remaining_thinking_tokens_after_next() {
        Some(remaining_thinking_tokens) => configured_depth.min(remaining_thinking_tokens),
        None => configured_depth,
    };
    let round_start = MtpRoundStart {
        last_chosen_token_id,
        starting_position_tokens: active_request.next_position_tokens,
        maximum_draft_count: depth,
    };
    let started_at = std::time::Instant::now();
    let mut prepared = {
        let session = drafting.session.as_mut().ok_or_else(|| {
            text_generation::engine_errors::fatal_engine_error(
                "missing MTP session for drafted round",
            )
        })?;
        model.draft_mtp_round_candidates(
            session,
            round_start,
            drafting.target_token_choice,
            &mut active_request.performance_attribution,
        )?
    };
    let chained_extension = extend_mtp_draft_with_suffix_chain(
        model,
        active_request,
        drafting,
        &mut prepared.draft_token_ids,
    );
    let verified_row_count = prepared.draft_token_ids.len() + 1;
    let logit_constraints = build_sequential_logit_constraints(active_request);
    let session = drafting.session.as_mut().ok_or_else(|| {
        text_generation::engine_errors::fatal_engine_error("missing MTP session for drafted round")
    })?;
    model.begin_decode_astro_expert_cache_forward_of_rows(verified_row_count);
    let outcome = model.verify_prepared_mtp_round(
        session,
        round_start,
        prepared,
        &mut active_request.request_decoder_state,
        drafting.target_token_choice,
        logit_constraints.as_ref(),
        &mut active_request.performance_attribution,
    );
    model.end_decode_astro_expert_cache_forward();
    let round_outcome = outcome?;
    let round_milliseconds = started_at.elapsed().as_secs_f64() * 1_000.0;
    if let Some(policy) = model.reply_measurement.draft_policy.borrow_mut().as_mut() {
        policy.observe_latency(verified_row_count, round_milliseconds);
        policy
            .observe_neural_throughput(round_outcome.accepted_draft_count + 1, round_milliseconds);
    }
    observe_adaptive_mtp_round_outcome(
        drafting,
        depth,
        round_outcome.accepted_draft_count,
        round_milliseconds,
        chained_extension,
    );
    if let Some(latency_seed) = drafting.adaptive_depth.export_latency_seed() {
        *model.reply_measurement.mtp_depth_latency_seed.borrow_mut() = Some(latency_seed);
    }
    Ok(finish_mtp_round(active_request, drafting, round_outcome))
}
