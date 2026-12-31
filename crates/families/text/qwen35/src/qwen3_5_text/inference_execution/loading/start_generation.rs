use crate::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_core::shared_execution::session_visual_embeddings;
use crate::{
    EngineGenerationStart, InferenceEngineError, PerformanceAttribution, TextInferenceRequest,
    TextSamplingStrategy, ThinkingBudgetState,
};
use text_generation::generation_loop::astro_ssd_prompt_cache_restore;
use text_generation::generation_loop::generation_start_steps;

use mlx_bridge::MlxArray;

use crate::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use crate::qwen3_5_core::shared_execution::astro_ssd_prompt_cache_visual_identity::{
    Qwen3_5AstroSsdPromptCacheVisualIdentity, Qwen3_5AstroSsdPromptCacheVisualIdentityInput,
};
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5RequestExtension;
use crate::qwen3_5_text::inference_execution::{Qwen3_5EngineState, fatal_runtime_error};
use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use engine_core::inference_engine::LoadProgressReporter;
use text_generation::RequestDecoderStateStack;
use text_generation::engine_errors::invalid_request_error;
use text_generation::generation_loop::engine_request_installation::{
    AdmittedGenerationSession, new_engine_request,
};
use text_generation::generation_loop::generation_request_validation;
use text_generation::generation_loop::generation_session_position::GenerationSessionPosition;

/// Everything the active-request installation consumes, grouped so the
/// installation reads as one named phase instead of a positional argument
/// tower.
struct InstallActiveGenerationRequest<'a> {
    request_decoder_state: RequestDecoderStateStack,
    prompt_token_ids: Vec<u32>,
    sampling_strategy: TextSamplingStrategy,
    random_state: Option<MlxArray>,
    inference_request: &'a mut TextInferenceRequest,
    thinking_budget_state: ThinkingBudgetState,
    reserved_context_tokens: usize,
    can_use_astro_ssd_prompt_cache: bool,
    astro_ssd_prompt_cache_block_causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
    restored_prompt_prefix_session: GenerationSessionPosition,
    visual_embeddings: Option<MlxArray>,
    pipelined_visual_prefill: Option<crate::qwen3_5_core::vision::PipelinedVisualPrefillState>,
    has_precomputed_visual_embeddings: bool,
    has_processed_visual_images: bool,
    image_pad_token_id: u32,
    performance_attribution: PerformanceAttribution,
}

/// What a generation request says about its prompt, read once before the
/// session is assembled.
struct PromptFacts {
    prompt_token_ids: Vec<u32>,
    image_pad_token_id: u32,
    prompt_image_pad_token_count: usize,
    has_precomputed_visual_embeddings: bool,
    has_processed_visual_images: bool,
    can_use_astro_ssd_prompt_cache: bool,
}

impl Qwen3_5EngineState {
    pub(in crate::qwen3_5_text::inference_execution) fn start_generation(
        &mut self,
        inference_request: TextInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        self.start_generation_with_progress(inference_request, &LoadProgressReporter::default())
    }

    pub(in crate::qwen3_5_text::inference_execution) fn start_generation_with_progress(
        &mut self,
        mut inference_request: TextInferenceRequest,
        progress_reporter: &LoadProgressReporter,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        // An `astro_ssd_prompt_cache` restore or the vision encoder uses the
        // GPU before any forward, which a waiting program measurement must
        // not read through.
        self.neural_engine_prefill.note_gpu_used();
        let request_id = inference_request.request_id();
        let taken_performance_attribution = inference_request.take_performance_attribution();
        let performance_attribution = generation_start_steps::ensure_no_active_generation(
            self,
            &inference_request,
            taken_performance_attribution,
        )?;
        let reserved_context_tokens =
            generation_request_validation::validate_generation_request_and_resolve_reserved_context(
                &self.core.generation_request_limits(),
                &inference_request,
            )?;
        let thinking_budget_state = self.build_thinking_budget_state(&inference_request)?;
        let is_first_active_slot = !self.core.has_active_requests();
        let astro_decoder_state_cache_layout =
            self.prepare_model_for_slot_start(is_first_active_slot)?;
        self.release_incompatible_retained_turn_session(&inference_request);
        // No request is refused for memory (issue #1902): the governor sets
        // the prompt's stored state aside and the kept weights give back
        // what that displaces.
        self.govern_request_start(&inference_request, is_first_active_slot);
        // Everything below can still fail; a request that never starts must
        // not leave the memory governor holding its prompt's stored state.
        let admitted_generation_start = self.assemble_admitted_generation_session(
            &mut inference_request,
            &astro_decoder_state_cache_layout,
            reserved_context_tokens,
            thinking_budget_state,
            performance_attribution,
            progress_reporter,
        );
        if admitted_generation_start.is_err()
            && let Some(model) = self.core.model.as_ref()
        {
            let retained_idle_bytes = self
                .core
                .retained_live_turn_sessions
                .total_retained_payload_bytes();
            model.set_retained_idle_context_bytes(retained_idle_bytes);
            if !self.core.has_active_requests() {
                model.govern_request_end(request_id.value(), retained_idle_bytes);
            } else {
                model.govern_settle_context_bytes(self.core.total_context_payload_bytes());
                model.govern_visual_embeddings_workspace(
                    self.core.total_visual_embeddings_payload_bytes(),
                );
            }
        }
        admitted_generation_start
    }

    fn release_incompatible_retained_turn_session(
        &mut self,
        inference_request: &TextInferenceRequest,
    ) {
        let adoption_disabled = self.core.astro_ssd_prompt_cache.is_none()
            || !self
                .core
                .chunking
                .experimental_in_memory_prefix_adoption_enabled;
        // Only uncacheable precomputed visual embeddings lack per-block causal
        // hashes; processed visual images safely adopt in place via
        // `block_causal_inputs` (#3699).
        let visual_clears_solo_slot = self.core.retained_live_turn_sessions.capacity() <= 1
            && inference_request.has_visual_embeddings();
        if (adoption_disabled || visual_clears_solo_slot)
            && self.core.retained_live_turn_sessions.clear()
            && let Some(model) = self.core.model.as_ref()
        {
            let _ = model
                .runtime()
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
            model.set_retained_idle_context_bytes(0);
            if !self.core.has_active_requests() {
                model.govern_settle_context_bytes(0);
            }
        }
    }

    fn reconcile_retained_sessions_when_cache_skipped(&mut self, prompt_facts: &PromptFacts) {
        if !prompt_facts.can_use_astro_ssd_prompt_cache {
            self.reconcile_retained_sessions_for_incoming_prompt(
                prompt_facts.prompt_token_ids.len(),
            );
        }
    }

    fn prepare_model_for_slot_start(
        &self,
        is_first_active_slot: bool,
    ) -> Result<AstroDecoderStateCacheLayout, InferenceEngineError> {
        let model = self.core.loaded_model()?;
        if is_first_active_slot {
            model.forget_expert_layer_states();
            // A fresh request observes a fresh SSD-read tally so the label
            // emitted across this request's lifecycle reflects only this
            // request's expert storage reads (issue #1533).
            model.begin_request_expert_storage_read_observation();
        }
        Ok(model.astro_decoder_state_cache_layout().clone())
    }

    /// Tells the memory governor a request starts reading its prompt, in
    /// spans of at most the configured chunk or the prompt itself when shorter.
    fn govern_request_start(
        &self,
        inference_request: &TextInferenceRequest,
        is_first_active_slot: bool,
    ) {
        let Some(model) = self.core.model.as_ref() else {
            return;
        };
        let prompt_token_count =
            u64::try_from(inference_request.input_token_ids().len()).unwrap_or(u64::MAX);
        if !is_first_active_slot {
            let incoming_prompt_bytes = prompt_token_count.saturating_mul(
                u64::try_from(self.core.context_memory_reservation_bytes_per_token)
                    .unwrap_or(u64::MAX),
            );
            model.govern_settle_context_bytes(
                self.core
                    .total_context_payload_bytes()
                    .saturating_add(incoming_prompt_bytes),
            );
            return;
        }
        let maximum_chunk_tokens = u32::try_from(
            self.core
                .prompt_processing_chunk_sizer
                .maximum_prompt_processing_chunk_size_tokens(),
        )
        .unwrap_or(u32::MAX);
        let effective_span_token_count =
            u32::try_from(prompt_token_count.min(u64::from(maximum_chunk_tokens)))
                .unwrap_or(maximum_chunk_tokens)
                .max(1);
        model.govern_request_start(prompt_token_count, effective_span_token_count);
    }

    /// Installs Qwen 4 prefill-tail warm-up tracking on `request_decoder_state`
    /// when a loaded model is projected to offload sparse KV after prefill.
    fn maybe_enable_qwen4_prefill_tail_warmup(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        prompt_token_count: usize,
    ) {
        if let Some(model) = self.core.model.as_ref() {
            crate::qwen3_5_text::inference_execution::sparse_kv_offload_handoff::maybe_enable_qwen4_prefill_tail_warmup_tracking(
                model,
                request_decoder_state,
                prompt_token_count,
            );
        }
    }

    /// Builds the request's thinking-budget state machine through the shared
    /// start step.
    fn build_thinking_budget_state(
        &self,
        inference_request: &TextInferenceRequest,
    ) -> Result<ThinkingBudgetState, InferenceEngineError> {
        generation_start_steps::build_thinking_budget_state(
            self.core.think_end_token_id,
            inference_request,
        )
    }

    /// Assembles the admitted session: sampling state, prompt metadata, visual
    /// identity and embeddings, `astro_ssd_prompt_cache` prefix restore, and the active-request
    /// installation. Runs after admission; every failure here resumes expert
    /// retention in the caller.
    #[allow(clippy::too_many_arguments)]
    fn assemble_admitted_generation_session(
        &mut self,
        inference_request: &mut TextInferenceRequest,
        astro_decoder_state_cache_layout: &AstroDecoderStateCacheLayout,
        reserved_context_tokens: usize,
        thinking_budget_state: ThinkingBudgetState,
        mut performance_attribution: PerformanceAttribution,
        progress_reporter: &LoadProgressReporter,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let sampling_strategy = inference_request.sampling_strategy();
        let random_state =
            generation_start_steps::resolve_sampling_random_state(self, sampling_strategy)?;
        let prompt_facts = self.read_prompt_facts(inference_request)?;
        let visual_astro_ssd_prompt_cache_identity = self
            .prepare_visual_astro_ssd_prompt_cache_identity(
                inference_request,
                &prompt_facts,
                &mut performance_attribution,
            )?;
        let precomputed_visual_embeddings =
            generation_start_steps::prepare_precomputed_visual_embeddings(
                self,
                inference_request,
                prompt_facts.prompt_image_pad_token_count,
            )?;
        let mut request_decoder_state =
            self.empty_request_decoder_state(astro_decoder_state_cache_layout)?;
        self.reconcile_retained_sessions_when_cache_skipped(&prompt_facts);
        let restored_prompt_prefix_session =
            astro_ssd_prompt_cache_restore::restored_generation_session_position_with_progress(
                self,
                astro_ssd_prompt_cache_restore::AstroSsdPromptCachePrefixRestore {
                    request_id: inference_request.request_id(),
                    prompt_token_ids: &prompt_facts.prompt_token_ids,
                    block_causal_inputs: &visual_astro_ssd_prompt_cache_identity
                        .block_causal_inputs,
                    total_context_tokens: reserved_context_tokens,
                },
                prompt_facts.can_use_astro_ssd_prompt_cache,
                &mut request_decoder_state,
                &mut performance_attribution,
                progress_reporter,
            )?;
        // Install prefill-tail warm-up tracking after `astro_ssd_prompt_cache`
        // prefix restore so a restore/reset never discards the tracker.
        self.maybe_enable_qwen4_prefill_tail_warmup(
            &mut request_decoder_state,
            prompt_facts.prompt_token_ids.len(),
        );
        let prepared_visual_embeddings =
            session_visual_embeddings::prepare_session_visual_embeddings_with_progress(
                self,
                inference_request,
                precomputed_visual_embeddings,
                prompt_facts.has_processed_visual_images,
                session_visual_embeddings::SessionVisualEmbeddingPlacement {
                    prompt_token_ids: &prompt_facts.prompt_token_ids,
                    prefill_cursor: restored_prompt_prefix_session.prefill_cursor,
                    ordered_image_visual_embedding_row_counts:
                        &visual_astro_ssd_prompt_cache_identity
                            .ordered_image_visual_embedding_row_counts,
                    image_pad_token_id: prompt_facts.image_pad_token_id,
                },
                &mut performance_attribution,
                progress_reporter,
            )?;
        self.install_active_generation_request(InstallActiveGenerationRequest {
            request_decoder_state,
            prompt_token_ids: prompt_facts.prompt_token_ids,
            sampling_strategy,
            random_state,
            inference_request,
            thinking_budget_state,
            reserved_context_tokens,
            can_use_astro_ssd_prompt_cache: prompt_facts.can_use_astro_ssd_prompt_cache,
            astro_ssd_prompt_cache_block_causal_inputs: visual_astro_ssd_prompt_cache_identity
                .block_causal_inputs,
            restored_prompt_prefix_session,
            visual_embeddings: prepared_visual_embeddings.initial_visual_embeddings,
            pipelined_visual_prefill: prepared_visual_embeddings.pipelined_visual_prefill,
            has_precomputed_visual_embeddings: prompt_facts.has_precomputed_visual_embeddings,
            has_processed_visual_images: prompt_facts.has_processed_visual_images,
            image_pad_token_id: prompt_facts.image_pad_token_id,
            performance_attribution,
        })
    }

    /// Reads what the request says about its prompt: the token ids, how many
    /// of them are image placeholders, which visual inputs it carries, and
    /// whether it may use the `astro_ssd_prompt_cache`.
    fn read_prompt_facts(
        &self,
        inference_request: &TextInferenceRequest,
    ) -> Result<PromptFacts, InferenceEngineError> {
        let prompt_token_ids = inference_request.input_token_ids().to_vec();
        let image_pad_token_id = inference_request.image_pad_token_id().ok_or_else(|| {
            invalid_request_error("generation request is missing the image-pad token ID")
        })?;
        let prompt_image_pad_token_count =
            count_image_pad_tokens(&prompt_token_ids, image_pad_token_id);
        let has_precomputed_visual_embeddings = inference_request.has_visual_embeddings();
        let has_processed_visual_images = inference_request.has_processed_visual_images();
        let can_use_astro_ssd_prompt_cache = request_may_use_astro_ssd_prompt_cache(
            self.core.astro_ssd_prompt_cache.is_some(),
            has_precomputed_visual_embeddings,
        );
        Ok(PromptFacts {
            prompt_token_ids,
            image_pad_token_id,
            prompt_image_pad_token_count,
            has_precomputed_visual_embeddings,
            has_processed_visual_images,
            can_use_astro_ssd_prompt_cache,
        })
    }

    /// Prepares the visual identity the `astro_ssd_prompt_cache` keys a
    /// prompt with images by.
    fn prepare_visual_astro_ssd_prompt_cache_identity(
        &self,
        inference_request: &TextInferenceRequest,
        prompt_facts: &PromptFacts,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Qwen3_5AstroSsdPromptCacheVisualIdentity, InferenceEngineError> {
        Qwen3_5AstroSsdPromptCacheVisualIdentity::prepare(
            inference_request,
            Qwen3_5AstroSsdPromptCacheVisualIdentityInput {
                prompt_token_ids: &prompt_facts.prompt_token_ids,
                prompt_image_pad_token_count: prompt_facts.prompt_image_pad_token_count,
                image_pad_token_id: prompt_facts.image_pad_token_id,
                astro_ssd_prompt_cache: self.core.astro_ssd_prompt_cache.as_deref(),
                can_use_astro_ssd_prompt_cache: prompt_facts.can_use_astro_ssd_prompt_cache,
            },
            performance_attribution,
        )
    }

    /// A fresh decoder state for the request, sized for the model's layout and
    /// the engine's full-attention growth step, with an empty
    /// `Qwen4ExpRequestState` pre-installed on Qwen 4 / Flash-Next models so
    /// `astro_ssd_prompt_cache` restores can populate it directly.
    fn empty_request_decoder_state(
        &self,
        astro_decoder_state_cache_layout: &AstroDecoderStateCacheLayout,
    ) -> Result<RequestDecoderStateStack, InferenceEngineError> {
        let mut request_decoder_state = RequestDecoderStateStack::
            empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
                astro_decoder_state_cache_layout,
                self.core.full_attention_kv_state_growth_tokens,
            )
            .map_err(fatal_runtime_error)?;
        self.core
            .loaded_model()?
            .flash_next()
            .install_empty_qwen4_exp_state_if_needed(&mut request_decoder_state)
            .map_err(|execution_error| {
                crate::qwen3_5_text::inference_execution::fatal_engine_error(
                    execution_error.to_string(),
                )
            })?;
        Ok(request_decoder_state)
    }

    /// Installs the assembled session as the engine's active request and
    /// builds the generation-start contract the caller observes. The
    /// performance attribution moves into the request here, exactly as the
    /// original single body did.
    fn install_active_generation_request(
        &mut self,
        install_inputs: InstallActiveGenerationRequest<'_>,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        let InstallActiveGenerationRequest {
            request_decoder_state,
            prompt_token_ids,
            sampling_strategy,
            random_state,
            inference_request,
            thinking_budget_state,
            reserved_context_tokens,
            can_use_astro_ssd_prompt_cache,
            astro_ssd_prompt_cache_block_causal_inputs,
            restored_prompt_prefix_session,
            visual_embeddings,
            pipelined_visual_prefill,
            has_precomputed_visual_embeddings,
            has_processed_visual_images,
            image_pad_token_id,
            performance_attribution,
        } = install_inputs;
        let initial_prompt_processing_phase = (restored_prompt_prefix_session.prefill_cursor
            < prompt_token_ids.len())
        .then_some(ipc_protocol::WorkerPromptProcessingPhase::Target);
        let astro_ssd_prompt_cache_is_available = self.core.astro_ssd_prompt_cache.is_some();
        let mut request_extension =
            Qwen3_5RequestExtension::for_new_request(reserved_context_tokens);
        request_extension.pipelined_visual_prefill = pipelined_visual_prefill;
        self.core.insert_active_request(new_engine_request(
            AdmittedGenerationSession {
                request_decoder_state,
                prompt_token_ids,
                can_use_astro_ssd_prompt_cache,
                astro_ssd_prompt_cache_block_causal_inputs,
                astro_ssd_prompt_cache_is_available,
                session_position: &restored_prompt_prefix_session,
                sampling_strategy,
                random_state,
                inference_request,
                visual_embeddings,
                has_visual_inputs: has_precomputed_visual_embeddings || has_processed_visual_images,
                image_pad_token_id,
                thinking_budget_state,
                performance_attribution,
            },
            request_extension,
        ));
        let visual_embedding_bytes = self.core.total_visual_embeddings_payload_bytes();
        if visual_embedding_bytes > 0
            && let Some(model) = self.core.model.as_ref()
        {
            model.govern_visual_embeddings_workspace(visual_embedding_bytes);
        }
        let restored_prompt_prefix_token_count =
            u32::try_from(restored_prompt_prefix_session.prefill_cursor).map_err(|_| {
                crate::qwen3_5_text::inference_execution::fatal_engine_error(
                    "restored prompt prefix exceeds the u32 range",
                )
            })?;
        generation_start_steps::build_generation_start_contract(
            self,
            restored_prompt_prefix_token_count,
            initial_prompt_processing_phase,
            restored_prompt_prefix_session.astro_ssd_prompt_cache_diagnostics,
        )
    }
}

/// How many of the prompt's tokens are image placeholders.
fn count_image_pad_tokens(prompt_token_ids: &[u32], image_pad_token_id: u32) -> usize {
    prompt_token_ids
        .iter()
        .filter(|token_id| **token_id == image_pad_token_id)
        .count()
}

/// Whether the request may use the `astro_ssd_prompt_cache`: it must be
/// available, and a request carrying precomputed visual embeddings never uses
/// it.
///
/// Persistent snapshots currently contain target decoder state only. Prefer target-only
/// execution whenever the `astro_ssd_prompt_cache` is available so optional prediction artifacts retain
/// prompt reuse without restoring an incompatible shifted history.
fn request_may_use_astro_ssd_prompt_cache(
    astro_ssd_prompt_cache_is_available: bool,
    has_precomputed_visual_embeddings: bool,
) -> bool {
    astro_ssd_prompt_cache_is_available && !has_precomputed_visual_embeddings
}

#[cfg(test)]
#[path = "start_generation_tests.rs"]
mod start_generation_tests;
