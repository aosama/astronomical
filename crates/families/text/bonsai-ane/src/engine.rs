//! Owner-thread execution engine for pure Apple Neural Engine Ternary-Bonsai.
//!
//! Runs 100% on the Apple Neural Engine via [`StatefulDecoderStack`] with zero
//! MLX or GPU allocations. Prompt prefill advances one width bucket per
//! `decode_next_token` tick so callers receive streaming progress and can
//! cancel mid-prompt; decode emits one token per tick via zero-copy aliased
//! IOSurfaces and locked-surface sampling. When `astro_ssd_prompt_cache` is
//! enabled, prefixes are restored directly into `MLState` across single-bank
//! and multi-bank tiers and newly computed blocks are published in the
//! background.

use std::path::PathBuf;
use std::time::Instant;

use engine_core::ExpertResidencyTelemetry;
use engine_core::inference_engine::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngineError, LoadProgressReporter, MlxInferenceExecution,
};
use engine_core::memory::telemetry::MlxMemoryLimitAdjustment;
use engine_core::mlx_inference_engine::MlxInferenceEngine;
use ipc_protocol::{
    DraftModelGeneration, DraftModelLocation, DraftModelStatus, ExpertMemoryMode,
    NeuralEngineChunkPlacement, NeuralEngineChunkReport, NeuralEnginePrefillStatus,
    RequestDraftingStatistics, RequestId, WorkerDenseLayerResidency, WorkerEvent,
    WorkerPromptWorkReuse,
};
use model_discovery::families::bonsai_ane::bundle_size_bytes;
use neural_engine::decoder_run::locked_surface_sampling::SamplingParameters;
use neural_engine::decoder_run::stateful_decoder_stack::VisualTokenSplice;
use neural_engine::decoder_run::token_sampling::SeededDraws;
use text_generation::TextInferenceRequest;

use crate::bucket_preparation::{
    encode_request_images, prepare_state_and_buckets_for_request, run_error_to_fatal,
};
use crate::dflash_speculation::{
    AneSpeculationSession, finalize_request_speculation, open_request_speculation_session,
};
use crate::loader::{
    BonsaiAneLoadOptions, LoadedBonsaiAneModel, load_bonsai_ane_bundle_with_options,
};
use crate::prompt_cache_layout::{count_image_pad_tokens, next_prefill_stop_position};
use crate::prompt_cache_session::{
    BonsaiAnePromptCacheConfig, BonsaiAnePromptCacheSession, BonsaiAneRequestCacheState,
};
use crate::sampling::sampling_from_strategy;

/// The engine handle held by the worker.
pub type BonsaiAneTextEngine = MlxInferenceEngine<BonsaiAneInferenceExecution>;

struct ActiveAneRequest {
    request_id: RequestId,
    prompt_tokens: Vec<u32>,
    prompt_cursor: usize,
    stop_positions: Vec<usize>,
    visual_embeddings_fp16: Vec<u16>,
    visual_token_cursor: usize,
    image_pad_token_id: Option<u32>,
    prefill_finished: bool,
    pending_first_token: Option<u32>,
    last_emitted_token: Option<u32>,
    generated_count: u16,
    max_output_tokens: u16,
    sampling: SamplingParameters,
    draws: SeededDraws,
    emitted_first_decode_latency: bool,
    cache_state: Option<BonsaiAneRequestCacheState>,
    speculation: Option<AneSpeculationSession>,
}

/// Synchronous owner-thread execution state for a pure-ANE Ternary-Bonsai model.
pub struct BonsaiAneInferenceExecution {
    model_directory: PathBuf,
    eos_token_ids: Vec<u32>,
    load_options: BonsaiAneLoadOptions,
    prompt_cache_config: Option<BonsaiAnePromptCacheConfig>,
    prompt_cache: Option<BonsaiAnePromptCacheSession>,
    loaded: Option<LoadedBonsaiAneModel>,
    active_request: Option<ActiveAneRequest>,
}

impl BonsaiAneInferenceExecution {
    #[must_use]
    pub fn new(model_directory: PathBuf, eos_token_ids: Vec<u32>) -> Self {
        Self {
            model_directory,
            eos_token_ids,
            load_options: BonsaiAneLoadOptions::default(),
            prompt_cache_config: None,
            prompt_cache: None,
            loaded: None,
            active_request: None,
        }
    }

    /// Enables or disables the optional hybrid Metal GPU 2-bit tied LM head
    /// (`#3481`). Defaults to `false` (pure ANE).
    #[must_use]
    pub fn with_hybrid_metal_lm_head(mut self, enabled: bool) -> Self {
        self.load_options.enable_hybrid_metal_lm_head = enabled;
        self
    }

    /// Dynamically toggles between the attached hybrid Metal GPU LM head and
    /// pure-ANE `output_head.mlmodelc` (e.g., to yield GPU to TTS/image work).
    pub fn set_prefer_metal_lm_head(&mut self, enabled: bool) {
        self.load_options.enable_hybrid_metal_lm_head = enabled;
        if let Some(loaded) = self.loaded.as_mut() {
            loaded.stack.set_prefer_metal_lm_head(enabled);
        }
    }

    /// Attaches an `astro_ssd_prompt_cache` configuration to open once the
    /// bundle finishes loading.
    #[must_use]
    pub fn with_astro_ssd_prompt_cache(mut self, config: BonsaiAnePromptCacheConfig) -> Self {
        self.prompt_cache_config = Some(config);
        self
    }

    fn advance_one_prefill_step(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let started = Instant::now();
        let loaded = require_loaded_mut(&mut self.loaded)?;
        loaded.poll_background_speculative_warmup();
        let active = require_active_request_mut(&mut self.active_request, request_id)?;
        let next_stop = next_prefill_stop_position(
            active.prompt_cursor,
            &active.stop_positions,
            active.prompt_tokens.len(),
        );
        let step_len = loaded
            .stack
            .next_resident_prefill_step_width(next_stop - active.prompt_cursor);
        let step_start_pos = active.prompt_cursor;
        let is_final_prompt_chunk = active.prompt_cursor + step_len == active.prompt_tokens.len();
        let last_width = ingest_prompt_slice(loaded, active, step_len)?;
        if let Some(speculation) = active.speculation.as_mut() {
            let step_tokens = &active.prompt_tokens[step_start_pos..step_start_pos + last_width];
            speculation
                .record_step_taps(
                    &loaded.stack,
                    step_start_pos,
                    step_tokens,
                    Some(&active.prompt_tokens),
                )
                .map_err(run_error_to_fatal)?;
        }
        active.prompt_cursor += step_len;
        if let (Some(cache_session), Some(cache_state)) =
            (self.prompt_cache.as_ref(), active.cache_state.as_mut())
        {
            cache_session.capture_after_prefill_step(
                &loaded.stack,
                &active.prompt_tokens,
                cache_state,
                active.prompt_cursor,
            );
        }
        if is_final_prompt_chunk {
            loaded
                .stack
                .predict_head_from_last_step(last_width)
                .map_err(run_error_to_fatal)?;
            let first_token = loaded
                .stack
                .sample_next_token(active.sampling, &mut active.draws)
                .map_err(run_error_to_fatal)?;
            active.prefill_finished = true;
            active.pending_first_token = Some(first_token);
        }
        let elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(build_prefill_progress_event(active, step_len, elapsed_ms))
    }

    fn advance_one_decode_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let started = Instant::now();
        let (token_id, is_terminal, first_decode_elapsed, drafting_stats) =
            self.compute_next_decode_token(request_id, started)?;
        let generation_finalization = if is_terminal {
            self.active_request = None;
            Some(Box::new(self.generation_finalization(drafting_stats)))
        } else {
            None
        };
        Ok(GeneratedToken::TokenId {
            token_id,
            is_reasoning_token: false,
            expert_memory_mode: None,
            mlx_memory_telemetry: None,
            first_decode_forward_elapsed_millis: first_decode_elapsed,
            generation_finalization,
        })
    }

    fn compute_next_decode_token(
        &mut self,
        request_id: RequestId,
        started: Instant,
    ) -> Result<(u32, bool, Option<u64>, Option<RequestDraftingStatistics>), InferenceEngineError>
    {
        let active = require_active_request_mut(&mut self.active_request, request_id)?;
        let next_token = if let Some(first) = active.pending_first_token.take() {
            first
        } else if let Some(queued) = active
            .speculation
            .as_mut()
            .and_then(AneSpeculationSession::pop_queued_token)
        {
            queued
        } else {
            let loaded = require_loaded_mut(&mut self.loaded)?;
            sample_next_token_from_stack(loaded, active)?
        };
        active.generated_count = active.generated_count.saturating_add(1);
        active.last_emitted_token = Some(next_token);
        let is_eos = self.eos_token_ids.contains(&next_token);
        let hit_budget = active.generated_count >= active.max_output_tokens;
        let loaded_ref = self.loaded.as_ref().expect("loaded model present");
        let is_terminal =
            is_eos || hit_budget || loaded_ref.stack.position() >= loaded_ref.stack.context_slots();
        let stats = if is_terminal {
            finalize_request_speculation(&mut active.speculation, self.loaded.as_mut())
        } else {
            None
        };
        let first_latency = if !active.emitted_first_decode_latency {
            active.emitted_first_decode_latency = true;
            Some(started.elapsed().as_millis() as u64)
        } else {
            None
        };
        Ok((next_token, is_terminal, first_latency, stats))
    }

    fn active_request_mut(
        &mut self,
        request_id: RequestId,
    ) -> Result<&mut ActiveAneRequest, InferenceEngineError> {
        require_active_request_mut(&mut self.active_request, request_id)
    }

    /// Reports dense layer residency so Observatory never labels this dense
    /// pure-ANE model as serving sparse MoE experts from RAM.
    fn dense_residency_telemetry(&self) -> ExpertResidencyTelemetry {
        let dense_layers = self
            .loaded
            .as_ref()
            .and_then(|loaded| u32::try_from(loaded.manifest.total_layer_count()).ok())
            .filter(|&decoder_layer_count| decoder_layer_count > 0)
            .map(|decoder_layer_count| WorkerDenseLayerResidency {
                decoder_layer_count,
                kept_layer_count: decoder_layer_count,
                streamed_layer_payload_bytes: 0,
            });
        ExpertResidencyTelemetry {
            dense_layers,
            ..ExpertResidencyTelemetry::default()
        }
    }

    fn generation_finalization(
        &self,
        drafting_statistics: Option<RequestDraftingStatistics>,
    ) -> GenerationFinalization {
        let finalization =
            GenerationFinalization::new(None, None, Some(self.dense_residency_telemetry()));
        match drafting_statistics {
            Some(stats) => finalization.with_drafting_statistics(stats),
            None => finalization,
        }
    }
}

impl MlxInferenceExecution for BonsaiAneInferenceExecution {
    type Request = TextInferenceRequest;

    const USES_ZERO_MLX_GPU_MEMORY: bool = true;

    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        self.load_with_progress(&LoadProgressReporter::default())
    }

    fn load_with_progress(
        &mut self,
        progress: &LoadProgressReporter,
    ) -> Result<EngineLoadResult, InferenceEngineError> {
        let model = load_bonsai_ane_bundle_with_options(
            &self.model_directory,
            Some(progress),
            self.load_options,
        )
        .map_err(|failure| InferenceEngineError::Fatal {
            reason: format!("failed to load pure Neural Engine bundle: {failure}"),
        })?;
        if let Some(cache_config) = self.prompt_cache_config.as_ref() {
            self.prompt_cache = Some(BonsaiAnePromptCacheSession::open(
                cache_config,
                &model.manifest,
                &model.stack,
            )?);
        }
        let layer_count = model.manifest.total_layer_count() as u32;
        let max_width = model.stack.supported_widths().first().copied().unwrap_or(1) as u32;
        let bundle_bytes = bundle_size_bytes(&self.model_directory, &model.manifest);
        let draft_status =
            model
                .manifest
                .drafter
                .as_ref()
                .map_or(DraftModelStatus::None, |drafter| {
                    DraftModelStatus::Drafting {
                        generation: DraftModelGeneration::Dflash2,
                        location: DraftModelLocation::Bundled,
                        tree_node_budget: drafter.block_size.saturating_sub(1) as u32,
                    }
                });
        self.loaded = Some(model);
        Ok(EngineLoadResult::new()
            .with_minimum_mlx_memory_ceiling_bytes(1)
            .with_draft_model_status(draft_status)
            .with_neural_engine_prefill_status(NeuralEnginePrefillStatus::Active {
                layer_program_count: layer_count,
                neural_engine_tokens_per_chunk: max_width,
                chunk_token_count: max_width,
                measured_memory_bytes: bundle_bytes,
                measured_speed_percent: None,
            }))
    }

    fn start_generation(
        &mut self,
        inference_request: TextInferenceRequest,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        self.start_generation_with_progress(inference_request, &LoadProgressReporter::default())
    }

    fn start_generation_with_progress(
        &mut self,
        inference_request: TextInferenceRequest,
        progress: &LoadProgressReporter,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        if inference_request.input_token_ids().is_empty() {
            return Err(InferenceEngineError::Fatal {
                reason: "prompt must contain at least one token".to_owned(),
            });
        }
        let loaded = require_loaded_mut(&mut self.loaded)?;
        let prompt_tokens = inference_request.input_token_ids();
        let target_context_tokens = prompt_tokens
            .len()
            .saturating_add(1)
            .min(loaded.stack.context_slots());
        let image_pad_token_id = inference_request.image_pad_token_id();
        let total_image_pad_tokens = count_image_pad_tokens(prompt_tokens, image_pad_token_id);

        let (cache_state, restored_token_count, stop_positions) =
            prepare_state_and_buckets_for_request(
                self.prompt_cache.as_mut(),
                loaded,
                &inference_request,
                target_context_tokens,
                total_image_pad_tokens,
                Some(progress),
            )?;
        loaded.poll_background_speculative_warmup();
        let active_tier = loaded.stack.active_tier_slots();
        loaded.schedule_background_speculative_warmup(active_tier);
        loaded.maybe_schedule_next_tier_lookahead();
        let restored_image_pad_tokens =
            count_image_pad_tokens(&prompt_tokens[..restored_token_count], image_pad_token_id);
        let needs_vision_encoding = inference_request.has_processed_visual_images()
            && restored_image_pad_tokens < total_image_pad_tokens;
        let visual_embeddings_fp16 = if needs_vision_encoding {
            encode_request_images(loaded, &inference_request)?
        } else {
            Vec::new()
        };
        let (sampling, seed) = sampling_from_strategy(inference_request.sampling_strategy());
        let start_diagnostics = cache_state
            .as_ref()
            .and_then(|state| state.diagnostics.clone());
        let speculation =
            open_request_speculation_session(loaded, seed, prompt_tokens, restored_token_count);
        self.active_request = Some(build_active_request(
            &inference_request,
            restored_token_count,
            stop_positions,
            visual_embeddings_fp16,
            restored_image_pad_tokens,
            sampling,
            seed,
            cache_state,
            speculation,
        ));
        let restored_u32 = u32::try_from(restored_token_count).unwrap_or(u32::MAX);
        Ok(EngineGenerationStart::new(restored_u32)
            .with_astro_ssd_prompt_cache_diagnostics(start_diagnostics))
    }

    fn decode_next_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let prefill_finished = self.active_request_mut(request_id)?.prefill_finished;
        if !prefill_finished {
            return self.advance_one_prefill_step(request_id);
        }
        self.advance_one_decode_token(request_id)
    }

    fn inject_input_tokens(
        &mut self,
        request_id: RequestId,
        input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        let active = require_active_request_mut(&mut self.active_request, request_id)?;
        let loaded = require_loaded_mut(&mut self.loaded)?;
        let last_width = loaded
            .stack
            .ingest_prompt_tokens(&input_token_ids, &loaded.lexicon)
            .map_err(run_error_to_fatal)?;
        if last_width > 0 {
            if let Some(speculation) = active.speculation.as_mut() {
                speculation.record_committed_context_tokens(&input_token_ids);
            }
            loaded
                .stack
                .predict_head_from_last_step(last_width)
                .map_err(run_error_to_fatal)?;
            let next_token = loaded
                .stack
                .sample_next_token(active.sampling, &mut active.draws)
                .map_err(run_error_to_fatal)?;
            active.pending_first_token = Some(next_token);
        }
        Ok(())
    }

    fn cancel_generation(
        &mut self,
        request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        let mut drafting_stats = None;
        if let Some(active) = &mut self.active_request
            && active.request_id == request_id
        {
            drafting_stats =
                finalize_request_speculation(&mut active.speculation, self.loaded.as_mut());
            self.active_request = None;
            if let Some(loaded) = self.loaded.as_mut() {
                let _ = loaded.stack.restart();
            }
        }
        Ok(self.generation_finalization(drafting_stats))
    }

    fn collect_astro_ssd_prompt_cache_stats(
        &self,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        Ok(self
            .prompt_cache
            .as_ref()
            .map(BonsaiAnePromptCacheSession::stats_event))
    }

    fn clear_astro_ssd_prompt_cache(
        &mut self,
        model_id: Option<String>,
        clear_scope: ipc_protocol::AstroSsdPromptCacheClearScope,
    ) -> Result<Option<WorkerEvent>, InferenceEngineError> {
        let Some(cache_session) = self.prompt_cache.as_mut() else {
            return Ok(None);
        };
        cache_session
            .clear(model_id.as_deref(), clear_scope)
            .map(Some)
    }

    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        Ok(MlxMemoryLimitAdjustment::new(
            requested_mlx_memory_ceiling_bytes,
            0,
            1,
            ExpertMemoryMode::Resident,
            None,
        )
        .with_expert_residency_telemetry(self.dense_residency_telemetry()))
    }
}

fn require_loaded_mut(
    loaded: &mut Option<LoadedBonsaiAneModel>,
) -> Result<&mut LoadedBonsaiAneModel, InferenceEngineError> {
    loaded.as_mut().ok_or_else(|| InferenceEngineError::Fatal {
        reason: "pure Neural Engine model is not loaded".to_owned(),
    })
}

fn sample_next_token_from_stack(
    loaded: &mut LoadedBonsaiAneModel,
    active: &mut ActiveAneRequest,
) -> Result<u32, InferenceEngineError> {
    let prev_token = active
        .last_emitted_token
        .ok_or_else(|| InferenceEngineError::Fatal {
            reason: "decode requested before prompt produced an initial token".to_owned(),
        })?;
    let remaining_budget = active
        .max_output_tokens
        .saturating_sub(active.generated_count);
    loaded.poll_background_speculative_warmup();
    loaded.maybe_schedule_next_tier_lookahead();
    let speculation_is_resident = loaded.is_speculation_resident_for_active_tier();
    if !speculation_is_resident {
        let active_tier = loaded.stack.active_tier_slots();
        loaded.schedule_background_speculative_warmup(active_tier);
    }
    let can_speculate = speculation_is_resident
        && loaded
            .drafter
            .as_ref()
            .zip(active.speculation.as_ref())
            .is_some_and(|(drafter, speculation)| {
                speculation.can_speculate(
                    &loaded.stack,
                    drafter.manifest().block_size,
                    remaining_budget,
                )
            });
    if can_speculate {
        let drafter = loaded.drafter.as_mut().expect("drafter checked");
        let speculation = active.speculation.as_mut().expect("speculation checked");
        return speculation
            .run_speculative_round(
                drafter,
                &mut loaded.stack,
                &loaded.lexicon,
                prev_token,
                active.sampling,
            )
            .map_err(|failure| InferenceEngineError::Fatal {
                reason: format!("DFlash2 speculative round failed: {failure}"),
            });
    }
    let step_pos = loaded.stack.position();
    let plain_started = Instant::now();
    let sampled = loaded
        .stack
        .step_decode_token(
            prev_token,
            &loaded.lexicon,
            active.sampling,
            &mut active.draws,
        )
        .map_err(run_error_to_fatal)?;
    let plain_elapsed_ms = plain_started.elapsed().as_secs_f64() * 1_000.0;
    if let Some(speculation) = active.speculation.as_mut()
        && speculation.note_fallback_committed_token(
            prev_token,
            plain_elapsed_ms,
            speculation_is_resident,
        )
    {
        speculation
            .record_step_taps(&loaded.stack, step_pos, &[prev_token], None)
            .map_err(run_error_to_fatal)?;
    }
    Ok(sampled)
}

fn require_active_request_mut(
    active_request: &mut Option<ActiveAneRequest>,
    request_id: RequestId,
) -> Result<&mut ActiveAneRequest, InferenceEngineError> {
    let active = active_request
        .as_mut()
        .ok_or_else(|| InferenceEngineError::Fatal {
            reason: "no active pure Neural Engine request".to_owned(),
        })?;
    if active.request_id != request_id {
        return Err(InferenceEngineError::Fatal {
            reason: "request id does not match active pure Neural Engine request".to_owned(),
        });
    }
    Ok(active)
}

#[allow(clippy::too_many_arguments)]
fn build_active_request(
    inference_request: &TextInferenceRequest,
    restored_token_count: usize,
    stop_positions: Vec<usize>,
    visual_embeddings_fp16: Vec<u16>,
    restored_image_pad_tokens: usize,
    sampling: SamplingParameters,
    seed: u64,
    cache_state: Option<BonsaiAneRequestCacheState>,
    speculation: Option<AneSpeculationSession>,
) -> ActiveAneRequest {
    ActiveAneRequest {
        request_id: inference_request.request_id(),
        prompt_tokens: inference_request.input_token_ids().to_vec(),
        prompt_cursor: restored_token_count,
        stop_positions,
        visual_embeddings_fp16,
        visual_token_cursor: restored_image_pad_tokens,
        image_pad_token_id: inference_request.image_pad_token_id(),
        prefill_finished: false,
        pending_first_token: None,
        last_emitted_token: None,
        generated_count: 0,
        max_output_tokens: inference_request.max_output_tokens(),
        sampling,
        draws: SeededDraws::from_seed(seed),
        emitted_first_decode_latency: false,
        cache_state,
        speculation,
    }
}

fn build_prefill_progress_event(
    active: &ActiveAneRequest,
    step_len: usize,
    elapsed_ms: u64,
) -> GeneratedToken {
    let (prompt_work_reuse, astro_ssd_prompt_cache_diagnostics) =
        active.cache_state.as_ref().map_or_else(
            || (WorkerPromptWorkReuse::default(), None),
            |state| (state.prompt_work_reuse, state.diagnostics.clone()),
        );
    GeneratedToken::PrefillProgress {
        processed_token_count: step_len as u32,
        elapsed_millis: elapsed_ms,
        forward_prefill_chunk_elapsed_millis: elapsed_ms,
        completed_prefill_chunk_tokens: step_len as u32,
        mlx_memory_telemetry: None,
        expert_residency_telemetry: None,
        expert_memory_mode: None,
        prompt_work_reuse,
        astro_ssd_prompt_cache_diagnostics,
        neural_engine_chunk: Some(NeuralEngineChunkReport {
            placement: NeuralEngineChunkPlacement::BothEngines,
            chunk_token_count: step_len as u32,
            neural_engine_token_count: step_len as u32,
            elapsed_millis: elapsed_ms,
            is_prompt_warm: true,
        }),
        prompt_layer_progress: None,
    }
}

fn ingest_prompt_slice(
    loaded: &mut LoadedBonsaiAneModel,
    active: &mut ActiveAneRequest,
    step_len: usize,
) -> Result<usize, InferenceEngineError> {
    let prompt_slice = &active.prompt_tokens[active.prompt_cursor..active.prompt_cursor + step_len];
    if let Some(image_pad_token_id) = active.image_pad_token_id
        && !active.visual_embeddings_fp16.is_empty()
    {
        let mut splice = VisualTokenSplice {
            image_pad_token_id,
            visual_embeddings_fp16: &active.visual_embeddings_fp16,
            consumed_visual_tokens: active.visual_token_cursor,
        };
        let width = loaded
            .stack
            .ingest_prompt_tokens_with_visual_splice(
                prompt_slice,
                &loaded.lexicon,
                Some(&mut splice),
            )
            .map_err(run_error_to_fatal)?;
        active.visual_token_cursor = splice.consumed_visual_tokens;
        Ok(width)
    } else {
        loaded
            .stack
            .ingest_prompt_tokens(prompt_slice, &loaded.lexicon)
            .map_err(run_error_to_fatal)
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
