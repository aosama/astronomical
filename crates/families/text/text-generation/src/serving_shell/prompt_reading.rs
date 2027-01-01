//! Chunked prompt reading for [`HybridTextInferenceExecution`]:
//! - Policy-sized prompt stretches aligned to `astro_ssd_prompt_cache` blocks
//! - Multimodal `<|image_pad|>` embedding splicing
//! - Non-final stretch output-head vocabulary skipping (`prefill_chunk_state_only`)
//! - Final-stretch first-token sampling under the request's `TextSamplingStrategy`
//! - DFlash2 prompt-tail hidden-state tap capture (`4,096..8,192` token horizon)
//! - Background `astro_ssd_prompt_cache` block publication and `mlx_buffer_cache` reclaim

use std::collections::VecDeque;
use std::time::Instant;

use engine_core::inference_engine::{GeneratedToken, InferenceEngineError};
use engine_core::speculative_decoding::draft_policy::DenseBlockWidener;
use ipc_protocol::{DraftingSkipReason, RequestId};

use super::backend::HybridServingBackend;
use super::engine::{HybridEngineRequest, HybridReplyDrafting, HybridTextInferenceExecution};
use super::loaded_model::HybridLoadedModel;
use crate::TextSamplingStrategy;
use crate::astro_ssd_prompt_cache_capture::record_astro_ssd_prompt_cache_boundary_checkpoint;
use crate::generation_loop::prompt_reading_steps::{self, PromptStretch, PromptStretchTiming};
use crate::layers::hybrid_model::{HybridTapCaptureSpec, forward_hybrid_serving_stretch};
use crate::model::TextServingModel;
use crate::model::text_model::TextModel;
use crate::sampling_seed::{current_time_millis_since_unix_epoch, resolve_sampling_seed};
use crate::speculative::context_copy_proposer::ContextCopyProposer;
use crate::speculative::draft_round_payoff::DraftRoundPayoff;
use crate::speculative::draft_session::DraftSession;
use crate::speculative::draft_tree_round::resolve_capture_tap_layer_ids;
use crate::speculative::speculation_session_admission::{
    SpeculationSessionRequestProperties, should_admit_speculation_for_session,
    verification_token_choice_for_strategy,
};

const STREAMED_DRAFT_TAP_ROW_LIMIT: i32 = 4_096;
const MAX_MULTI_STRETCH_PROMPT_TAP_ROWS: i32 = STREAMED_DRAFT_TAP_ROW_LIMIT * 2;

impl<B: HybridServingBackend> HybridTextInferenceExecution<B> {
    pub(super) fn advance_prompt_prefill_if_pending(
        &mut self,
        request_id: RequestId,
        active_request: &mut HybridEngineRequest,
    ) -> Result<Option<GeneratedToken>, InferenceEngineError> {
        let total_tokens = active_request.input_token_ids.len();
        let span = prompt_reading_steps::resolve_next_prefill_chunk_span(
            self,
            active_request,
            total_tokens,
        );
        let Some(span) = span else {
            return Ok(None);
        };
        let stretch = PromptStretch {
            prefill_start: span.prefill_start,
            prefill_end: span.prefill_start + span.attempted_prefill_chunk_token_count,
        };
        let t0 = Instant::now();
        let checkpoints = self.execute_prompt_stretch(active_request, stretch, total_tokens)?;
        let timing = PromptStretchTiming {
            forward_chunk_started_at: t0,
            forward_chunk_elapsed_millis: u64::try_from(t0.elapsed().as_millis())
                .unwrap_or(u64::MAX),
        };
        prompt_reading_steps::publish_and_advance_durable_prefill_state(
            self,
            active_request,
            stretch,
            checkpoints,
        )?;
        prompt_reading_steps::reclaim_mlx_buffer_cache_after_prefill_chunk(
            self,
            request_id,
            active_request,
            stretch,
        )?;
        prompt_reading_steps::prefill_progress_token(
            self,
            active_request,
            request_id,
            stretch,
            timing,
            None,
        )
        .map(Some)
    }

    fn execute_prompt_stretch(
        &self,
        active_request: &mut HybridEngineRequest,
        read_stretch: PromptStretch,
        prompt_token_count: usize,
    ) -> Result<Vec<crate::AstroSsdPromptCacheBoundaryCheckpoint>, InferenceEngineError> {
        let loaded = self.core.loaded_model()?;
        let (boundary_plan, ends_on_block_boundary) =
            self.plan_stretch_boundary_checkpoints(active_request, read_stretch);
        let tap_plan =
            self.prepare_prompt_stretch_tap_capture(loaded, active_request, read_stretch);
        let tap_spec = tap_plan
            .as_ref()
            .map(|(tap_ids, start_offset)| HybridTapCaptureSpec {
                tap_layer_ids: tap_ids,
                keep_from_token_offset: *start_offset,
            });
        let stretch_token_ids = active_request.input_token_ids
            [read_stretch.prefill_start..read_stretch.prefill_end]
            .to_vec();
        let initial_hidden =
            loaded.embed_stretch_with_optional_visuals(active_request, &stretch_token_ids)?;
        let is_final_stretch = read_stretch.prefill_end >= prompt_token_count;
        let mut outcome = forward_hybrid_serving_stretch(
            &loaded.model,
            initial_hidden,
            stretch_token_ids.len(),
            active_request.next_position_tokens,
            &mut active_request.request_decoder_state,
            boundary_plan,
            tap_spec,
            is_final_stretch,
            &mut active_request.performance_attribution,
        )?;
        if ends_on_block_boundary {
            let stretch_tokens = read_stretch.token_count();
            record_astro_ssd_prompt_cache_boundary_checkpoint(
                loaded.runtime(),
                active_request,
                stretch_tokens,
                &[stretch_tokens],
                &mut outcome.boundary_checkpoints,
            )?;
        }
        if tap_spec.is_some() {
            append_captured_prompt_taps(
                loaded,
                active_request,
                &outcome.captured_layer_taps,
                outcome.first_tap_position,
            );
        }
        if is_final_stretch {
            let final_logits = outcome.final_logits.ok_or_else(|| {
                crate::engine_errors::fatal_engine_error(
                    "final prompt stretch produced no vocabulary logits",
                )
            })?;
            let first_reply_token = active_request.build_generated_token(loaded, &final_logits)?;
            loaded
                .async_evaluate_generation(
                    &first_reply_token,
                    &active_request.request_decoder_state,
                )
                .map_err(InferenceEngineError::from)?;
            active_request.set_pending_generated_token(first_reply_token);
        }
        Ok(outcome.boundary_checkpoints)
    }

    fn plan_stretch_boundary_checkpoints(
        &self,
        active_request: &HybridEngineRequest,
        stretch: PromptStretch,
    ) -> (Option<(Vec<usize>, usize)>, bool) {
        if !active_request.can_use_astro_ssd_prompt_cache {
            return (None, false);
        }
        let Some(store) = self.core.astro_ssd_prompt_cache.as_ref() else {
            return (None, false);
        };
        let block_tokens = store.model_contract_ref().block_token_count();
        split_interior_and_terminal_block_boundaries(stretch, block_tokens)
    }

    fn prepare_prompt_stretch_tap_capture(
        &self,
        loaded: &HybridLoadedModel<B>,
        active_request: &mut HybridEngineRequest,
        stretch: PromptStretch,
    ) -> Option<(Vec<i32>, usize)> {
        let Some(draft_runtime) = loaded.draft_runtime.as_ref() else {
            if let Some(skip_reason) = loaded.draft_load_skip_reason {
                active_request.engine_extension.drafting_skip_reason = Some(skip_reason);
            }
            return None;
        };
        if !request_allows_drafting(active_request) {
            active_request.engine_extension.drafting_skip_reason =
                Some(DraftingSkipReason::RequestSettings);
            return None;
        }
        let horizon =
            effective_prompt_tap_horizon(draft_runtime.drafter_configuration.context_row_limit());
        let remaining_tokens = active_request
            .input_token_ids
            .len()
            .saturating_sub(stretch.prefill_start);
        let prompt_end_position =
            u64::from(active_request.next_position_tokens).saturating_add(remaining_tokens as u64);
        let minimum_kept_position =
            prompt_end_position.saturating_sub(u64::try_from(horizon.max(1)).unwrap_or(1));
        let stretch_start_pos = u64::from(active_request.next_position_tokens);
        let stretch_end_pos = stretch_start_pos.saturating_add(stretch.token_count() as u64);
        if stretch_end_pos <= minimum_kept_position {
            return None;
        }
        ensure_draft_session_open(loaded, active_request);
        let keep_from_token_offset =
            usize::try_from(minimum_kept_position.saturating_sub(stretch_start_pos)).unwrap_or(0);
        let tap_layer_ids =
            resolve_capture_tap_layer_ids(false, &draft_runtime.drafter_configuration);
        Some((tap_layer_ids, keep_from_token_offset))
    }
}

/// Separates strictly interior block boundaries (`0 < offset < stretch.token_count()`,
/// collected mid-forward by `AstroSsdPromptCacheBoundaryCheckpointCollector`) from
/// a terminal block boundary (`stretch.prefill_end % block_tokens == 0`, captured
/// directly from `request_decoder_state` after the stretch finishes).
pub(super) fn split_interior_and_terminal_block_boundaries(
    stretch: PromptStretch,
    block_tokens: usize,
) -> (Option<(Vec<usize>, usize)>, bool) {
    if block_tokens == 0 || stretch.prefill_end <= stretch.prefill_start {
        return (None, false);
    }
    let mut interior_boundaries = Vec::new();
    let mut block_end = ((stretch.prefill_start / block_tokens) + 1) * block_tokens;
    while block_end < stretch.prefill_end {
        interior_boundaries.push(block_end - stretch.prefill_start);
        block_end += block_tokens;
    }
    let ends_on_block_boundary = stretch.prefill_end.is_multiple_of(block_tokens);
    let plan = (!interior_boundaries.is_empty()).then_some((interior_boundaries, block_tokens));
    (plan, ends_on_block_boundary)
}

pub(super) const fn effective_prompt_tap_horizon(configured_limit: Option<i32>) -> i32 {
    match configured_limit {
        Some(limit) if limit > 0 && limit < MAX_MULTI_STRETCH_PROMPT_TAP_ROWS => limit,
        _ => MAX_MULTI_STRETCH_PROMPT_TAP_ROWS,
    }
}

pub(super) fn request_allows_drafting(active_request: &HybridEngineRequest) -> bool {
    let properties = SpeculationSessionRequestProperties {
        sampling_strategy: verification_token_choice_for_strategy(
            &active_request.sampling_strategy,
        ),
        structured_generation_is_active: active_request.structured_generation.is_some(),
        forced_thinking_transition_is_pending: active_request.is_forcing_thinking_transition(),
        repetition_penalty_is_active: active_request.repetition_penalty_thousandths != 1_000,
        visual_embeddings_are_active: active_request.has_visual_inputs,
    };
    should_admit_speculation_for_session(&properties)
}

fn ensure_draft_session_open<B: HybridServingBackend>(
    loaded: &HybridLoadedModel<B>,
    active_request: &mut HybridEngineRequest,
) {
    if active_request.engine_extension.drafting.is_some() {
        return;
    }
    let keyed_seed = match active_request.sampling_strategy {
        TextSamplingStrategy::HighestLogit => 0,
        TextSamplingStrategy::TopKTopP { seed, .. } => {
            resolve_sampling_seed(seed, current_time_millis_since_unix_epoch)
        }
    };
    let mut session = DraftSession::new(keyed_seed);
    if let Some(static_lookup) = B::static_shortlist_lookup(&loaded.model) {
        session.configure_dynamic_shortlist(static_lookup, &active_request.input_token_ids);
    }
    let context_copy =
        ContextCopyProposer::from_prompt(&active_request.input_token_ids, true, None, None);
    active_request.engine_extension.drafting = Some(HybridReplyDrafting {
        session,
        emission_queue: VecDeque::new(),
        payoff: DraftRoundPayoff::default(),
        tokens_decided_by_last_step: 0,
        last_round_elapsed: None,
        context_copy,
        dense_block_widener: DenseBlockWidener::new(),
        has_indexed_first_reply_token: false,
    });
}

fn append_captured_prompt_taps<B: HybridServingBackend>(
    loaded: &HybridLoadedModel<B>,
    active_request: &mut HybridEngineRequest,
    captured_layer_taps: &[mlx_bridge::MlxArray],
    first_tap_position: i32,
) {
    let Some(draft_runtime) = loaded.draft_runtime.as_ref() else {
        return;
    };
    if captured_layer_taps.is_empty() {
        active_request.engine_extension.drafting_skip_reason =
            Some(DraftingSkipReason::NoPromptTaps);
        active_request.engine_extension.drafting = None;
        return;
    }
    let Some(drafting) = active_request.engine_extension.drafting.as_mut() else {
        return;
    };
    let horizon =
        effective_prompt_tap_horizon(draft_runtime.drafter_configuration.context_row_limit());
    let append_outcome = drafting
        .session
        .append_tap_rows(
            loaded.runtime(),
            Some(horizon),
            captured_layer_taps,
            first_tap_position,
        )
        .and_then(|()| drafting.session.evaluate_pending_tap_rows(loaded.runtime()));
    if let Err(tap_error) = append_outcome {
        tracing::warn!(%tap_error, "failed to append prompt taps to DFlash2 session");
        active_request.engine_extension.drafting_skip_reason =
            Some(DraftingSkipReason::NoPromptTaps);
        active_request.engine_extension.drafting = None;
    }
}
