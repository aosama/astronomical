//! Owner-thread execution engine for pure Apple Neural Engine Ternary-Bonsai.
//!
//! Runs 100% on the Apple Neural Engine via [`StatefulDecoderStack`] with zero
//! MLX or GPU allocations. Prompt prefill advances one width bucket per
//! `decode_next_token` tick so callers receive streaming progress and can
//! cancel mid-prompt; decode emits one token per tick via zero-copy aliased
//! IOSurfaces and locked-surface sampling.

use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bonsai_ane_discovery::bundle_size_bytes;
use engine_core::ExpertResidencyTelemetry;
use engine_core::inference_engine::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngineError, LoadProgressReporter, MlxInferenceExecution,
};
use engine_core::memory::telemetry::MlxMemoryLimitAdjustment;
use engine_core::mlx_inference_engine::MlxInferenceEngine;
use ipc_protocol::{
    ExpertMemoryMode, NeuralEngineChunkPlacement, NeuralEngineChunkReport,
    NeuralEnginePrefillStatus, RequestId, WorkerDenseLayerResidency, WorkerPromptWorkReuse,
};
use neural_engine::decoder_run::locked_surface_sampling::SamplingParameters;
use neural_engine::decoder_run::stateful_decoder_stack::{
    LazyChunkBucketSpec, VisualTokenSplice, load_lazy_chunk_bucket_spec,
};
use neural_engine::decoder_run::token_sampling::SeededDraws;
use neural_engine::decoder_run::vision_encoder_runner::{
    LazyVisionBucketSpec, load_lazy_vision_bucket_spec,
};
use text_generation::{TextInferenceRequest, TextSamplingStrategy};

use crate::loader::{
    BundleLoadProgress, LoadedBonsaiAneModel, load_bonsai_ane_bundle_with_progress,
};

/// The engine handle held by the worker.
pub type BonsaiAneTextEngine = MlxInferenceEngine<BonsaiAneInferenceExecution>;

struct ActiveAneRequest {
    request_id: RequestId,
    prompt_tokens: Vec<u32>,
    prompt_cursor: usize,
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
}

/// Synchronous owner-thread execution state for a pure-ANE Ternary-Bonsai model.
pub struct BonsaiAneInferenceExecution {
    model_directory: PathBuf,
    eos_token_ids: Vec<u32>,
    loaded: Option<LoadedBonsaiAneModel>,
    active_request: Option<ActiveAneRequest>,
}

impl BonsaiAneInferenceExecution {
    #[must_use]
    pub fn new(model_directory: PathBuf, eos_token_ids: Vec<u32>) -> Self {
        Self {
            model_directory,
            eos_token_ids,
            loaded: None,
            active_request: None,
        }
    }

    fn loaded_mut(&mut self) -> Result<&mut LoadedBonsaiAneModel, InferenceEngineError> {
        self.loaded
            .as_mut()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "pure Neural Engine model is not loaded".to_owned(),
            })
    }

    fn advance_one_prefill_step(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let started = Instant::now();
        let loaded = self
            .loaded
            .as_mut()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "pure Neural Engine model is not loaded".to_owned(),
            })?;
        let active = self
            .active_request
            .as_mut()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "no active pure Neural Engine request".to_owned(),
            })?;
        if active.request_id != request_id {
            return Err(InferenceEngineError::Fatal {
                reason: "request id does not match active pure Neural Engine request".to_owned(),
            });
        }
        let remaining = active.prompt_tokens.len() - active.prompt_cursor;
        let step_len = loaded.stack.next_prefill_step_width(remaining);
        let is_final_prompt_chunk = active.prompt_cursor + step_len == active.prompt_tokens.len();
        let prompt_slice =
            &active.prompt_tokens[active.prompt_cursor..active.prompt_cursor + step_len];
        let last_width = if let Some(image_pad_token_id) = active.image_pad_token_id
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
            width
        } else {
            loaded
                .stack
                .ingest_prompt_tokens(prompt_slice, &loaded.lexicon)
                .map_err(run_error_to_fatal)?
        };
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
        active.prompt_cursor += step_len;
        let elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(GeneratedToken::PrefillProgress {
            processed_token_count: step_len as u32,
            elapsed_millis: elapsed_ms,
            forward_prefill_chunk_elapsed_millis: elapsed_ms,
            completed_prefill_chunk_tokens: step_len as u32,
            mlx_memory_telemetry: None,
            expert_residency_telemetry: None,
            expert_memory_mode: None,
            prompt_work_reuse: WorkerPromptWorkReuse::default(),
            astro_ssd_prompt_cache_diagnostics: None,
            neural_engine_chunk: Some(NeuralEngineChunkReport {
                placement: NeuralEngineChunkPlacement::BothEngines,
                chunk_token_count: step_len as u32,
                neural_engine_token_count: step_len as u32,
                elapsed_millis: elapsed_ms,
                is_prompt_warm: true,
            }),
            prompt_layer_progress: None,
        })
    }

    fn advance_one_decode_token(
        &mut self,
        request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        let started = Instant::now();
        let (token_id, is_terminal, first_decode_elapsed) = {
            let active =
                self.active_request
                    .as_mut()
                    .ok_or_else(|| InferenceEngineError::Fatal {
                        reason: format!("no active request {request_id:?}"),
                    })?;
            if active.request_id != request_id {
                return Err(InferenceEngineError::Fatal {
                    reason: "decode requested for non-active request id".to_owned(),
                });
            }
            let next_token = if let Some(first) = active.pending_first_token.take() {
                first
            } else {
                let prev_token =
                    active
                        .last_emitted_token
                        .ok_or_else(|| InferenceEngineError::Fatal {
                            reason: "decode requested before prompt produced an initial token"
                                .to_owned(),
                        })?;
                let loaded = self
                    .loaded
                    .as_mut()
                    .ok_or_else(|| InferenceEngineError::Fatal {
                        reason: "pure Neural Engine model is not loaded".to_owned(),
                    })?;
                loaded
                    .stack
                    .step_decode_token(
                        prev_token,
                        &loaded.lexicon,
                        active.sampling,
                        &mut active.draws,
                    )
                    .map_err(run_error_to_fatal)?
            };
            active.generated_count = active.generated_count.saturating_add(1);
            active.last_emitted_token = Some(next_token);
            let is_eos = self.eos_token_ids.contains(&next_token);
            let hit_budget = active.generated_count >= active.max_output_tokens;
            let loaded = self.loaded.as_ref().expect("loaded model present");
            let hit_context = loaded.stack.position() >= loaded.stack.context_slots();
            let first_latency = if !active.emitted_first_decode_latency {
                active.emitted_first_decode_latency = true;
                Some(started.elapsed().as_millis() as u64)
            } else {
                None
            };
            (
                next_token,
                is_eos || hit_budget || hit_context,
                first_latency,
            )
        };
        let generation_finalization = if is_terminal {
            self.active_request = None;
            Some(Box::new(self.generation_finalization()))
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

    fn active_request_mut(
        &mut self,
        request_id: RequestId,
    ) -> Result<&mut ActiveAneRequest, InferenceEngineError> {
        let active = self
            .active_request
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

    fn generation_finalization(&self) -> GenerationFinalization {
        GenerationFinalization::new(None, None, Some(self.dense_residency_telemetry()))
    }
}

impl MlxInferenceExecution for BonsaiAneInferenceExecution {
    type Request = TextInferenceRequest;

    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        self.load_with_progress(&LoadProgressReporter::default())
    }

    fn load_with_progress(
        &mut self,
        progress: &LoadProgressReporter,
    ) -> Result<EngineLoadResult, InferenceEngineError> {
        let model = load_bonsai_ane_bundle_with_progress(&self.model_directory, Some(progress))
            .map_err(|failure| InferenceEngineError::Fatal {
                reason: format!("failed to load pure Neural Engine bundle: {failure}"),
            })?;
        let layer_count = model.manifest.total_layer_count() as u32;
        let max_width = model.stack.supported_widths().first().copied().unwrap_or(1) as u32;
        let bundle_bytes = bundle_size_bytes(&self.model_directory, &model.manifest);
        self.loaded = Some(model);
        Ok(EngineLoadResult::new()
            .with_minimum_mlx_memory_ceiling_bytes(1)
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
        let loaded = self.loaded_mut()?;
        loaded.stack.restart().map_err(run_error_to_fatal)?;
        prepare_cold_buckets_in_parallel(loaded, &inference_request, Some(progress))?;
        let target_context_tokens = inference_request
            .input_token_ids()
            .len()
            .saturating_add(1)
            .min(loaded.stack.context_slots());
        loaded
            .stack
            .prepare_for_target_context(target_context_tokens)
            .map_err(run_error_to_fatal)?;
        let visual_embeddings_fp16 = encode_request_images(loaded, &inference_request)?;
        let image_pad_token_id = inference_request.image_pad_token_id();
        let (sampling, seed) = sampling_from_strategy(inference_request.sampling_strategy());
        self.active_request = Some(ActiveAneRequest {
            request_id: inference_request.request_id(),
            prompt_tokens: inference_request.input_token_ids().to_vec(),
            prompt_cursor: 0,
            visual_embeddings_fp16,
            visual_token_cursor: 0,
            image_pad_token_id,
            prefill_finished: false,
            pending_first_token: None,
            last_emitted_token: None,
            generated_count: 0,
            max_output_tokens: inference_request.max_output_tokens(),
            sampling,
            draws: SeededDraws::from_seed(seed),
            emitted_first_decode_latency: false,
        });
        Ok(EngineGenerationStart::new(0))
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
        let active = self
            .active_request
            .as_mut()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "no active pure Neural Engine request".to_owned(),
            })?;
        if active.request_id != request_id {
            return Err(InferenceEngineError::Fatal {
                reason: "request id does not match active pure Neural Engine request".to_owned(),
            });
        }
        let loaded = self
            .loaded
            .as_mut()
            .ok_or_else(|| InferenceEngineError::Fatal {
                reason: "pure Neural Engine model is not loaded".to_owned(),
            })?;
        let last_width = loaded
            .stack
            .ingest_prompt_tokens(&input_token_ids, &loaded.lexicon)
            .map_err(run_error_to_fatal)?;
        if last_width > 0 {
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
        if let Some(active) = &self.active_request
            && active.request_id == request_id
        {
            self.active_request = None;
            if let Some(loaded) = self.loaded.as_mut() {
                let _ = loaded.stack.restart();
            }
        }
        Ok(self.generation_finalization())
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

/// Compiles every unloaded ANE bucket required by `inference_request`
/// (multi-token prefill buckets across all chunks plus any cold vision-tower
/// patch buckets) concurrently in one thread scope. Serial lazy loading across
/// vision + `prompt_128` + `prompt_32` took ~60s on a cold `coreml_model_cache`;
/// running them in parallel cuts cold first-prompt specialization by > 2x while
/// doing zero work when all needed buckets are already resident.
fn prepare_cold_buckets_in_parallel(
    loaded: &mut LoadedBonsaiAneModel,
    inference_request: &TextInferenceRequest,
    progress: Option<&LoadProgressReporter>,
) -> Result<(), InferenceEngineError> {
    let needed_tier_buckets = loaded
        .stack
        .required_buckets_for_prompt(inference_request.input_token_ids().len());
    let pending_decoder_buckets = loaded
        .stack
        .unloaded_bucket_specs_for_tier_widths(&needed_tier_buckets)
        .map_err(run_error_to_fatal)?;
    let pending_vision_buckets = collect_pending_vision_buckets(loaded, inference_request)?;
    let total_pending_units =
        count_pending_compilation_units(&pending_decoder_buckets, &pending_vision_buckets);
    if total_pending_units == 0 {
        return Ok(());
    }
    let compilation_progress = BundleLoadProgress::new(progress, total_pending_units);
    compilation_progress.emit_started();
    let (loaded_decoder_buckets, loaded_vision_buckets) = load_pending_buckets_in_parallel(
        &pending_decoder_buckets,
        &pending_vision_buckets,
        &compilation_progress,
    )?;
    for (bucket_index, programs) in loaded_decoder_buckets {
        loaded
            .stack
            .install_loaded_bucket(bucket_index, programs)
            .map_err(run_error_to_fatal)?;
    }
    if let Some(vision_encoder) = loaded.vision_encoder.as_mut() {
        for (slot_index, program) in loaded_vision_buckets {
            vision_encoder.install_loaded_bucket(slot_index, program);
        }
    }
    Ok(())
}

fn count_pending_compilation_units(
    pending_decoder_buckets: &[(usize, Vec<LazyChunkBucketSpec>)],
    pending_vision_buckets: &[(usize, LazyVisionBucketSpec)],
) -> u32 {
    let mut decoder_unit_count = 0usize;
    for (_, chunk_specs) in pending_decoder_buckets {
        decoder_unit_count = decoder_unit_count.saturating_add(chunk_specs.len());
    }
    u32::try_from(decoder_unit_count.saturating_add(pending_vision_buckets.len()))
        .unwrap_or(u32::MAX)
}

fn collect_pending_vision_buckets(
    loaded: &LoadedBonsaiAneModel,
    inference_request: &TextInferenceRequest,
) -> Result<Vec<(usize, LazyVisionBucketSpec)>, InferenceEngineError> {
    if !inference_request.has_processed_visual_images() {
        return Ok(Vec::new());
    }
    let Some(vision_encoder) = loaded.vision_encoder.as_ref() else {
        return Ok(Vec::new());
    };
    let mut patch_counts = Vec::with_capacity(inference_request.processed_visual_images().len());
    for processed_image in inference_request.processed_visual_images() {
        let grid = processed_image.image_grid;
        patch_counts.push((grid.height_patch_count as usize) * (grid.width_patch_count as usize));
    }
    vision_encoder
        .unloaded_bucket_specs_for_patch_counts(&patch_counts)
        .map_err(run_error_to_fatal)
}

type LoadedDecoderBucket = (usize, Vec<neural_engine::core_ml::CoreMlGraphProgram>);
type LoadedVisionBucket = (usize, neural_engine::core_ml::CoreMlGraphProgram);

fn load_pending_buckets_in_parallel(
    pending_decoder_buckets: &[(usize, Vec<LazyChunkBucketSpec>)],
    pending_vision_buckets: &[(usize, LazyVisionBucketSpec)],
    compilation_progress: &BundleLoadProgress<'_>,
) -> Result<(Vec<LoadedDecoderBucket>, Vec<LoadedVisionBucket>), InferenceEngineError> {
    std::thread::scope(|scope| {
        let mut decoder_handles = Vec::with_capacity(pending_decoder_buckets.len());
        for (bucket_index, chunk_specs) in pending_decoder_buckets {
            let mut chunk_handles = Vec::with_capacity(chunk_specs.len());
            for spec in chunk_specs {
                chunk_handles.push(scope.spawn(move || {
                    let program = load_lazy_chunk_bucket_spec(spec)?;
                    compilation_progress.mark_unit_completed();
                    Ok(program)
                }));
            }
            decoder_handles.push((*bucket_index, chunk_handles));
        }
        let mut vision_handles = Vec::with_capacity(pending_vision_buckets.len());
        for (slot_index, spec) in pending_vision_buckets {
            vision_handles.push((
                *slot_index,
                scope.spawn(move || {
                    let program = load_lazy_vision_bucket_spec(spec)?;
                    compilation_progress.mark_unit_completed();
                    Ok(program)
                }),
            ));
        }
        let loaded_decoder = join_decoder_bucket_handles(decoder_handles)?;
        let loaded_vision = join_vision_bucket_handles(vision_handles)?;
        Ok((loaded_decoder, loaded_vision))
    })
}

type ScopedProgramHandle<'scope> = std::thread::ScopedJoinHandle<
    'scope,
    Result<
        neural_engine::core_ml::CoreMlGraphProgram,
        neural_engine::decoder_run::run_error::DecoderRunError,
    >,
>;

fn join_decoder_bucket_handles<'scope>(
    decoder_handles: Vec<(usize, Vec<ScopedProgramHandle<'scope>>)>,
) -> Result<Vec<LoadedDecoderBucket>, InferenceEngineError> {
    let mut loaded_decoder = Vec::with_capacity(decoder_handles.len());
    for (bucket_index, chunk_handles) in decoder_handles {
        let mut programs = Vec::with_capacity(chunk_handles.len());
        for handle in chunk_handles {
            let program = handle
                .join()
                .expect("parallel ANE prefill loader thread panicked")
                .map_err(run_error_to_fatal)?;
            programs.push(program);
        }
        loaded_decoder.push((bucket_index, programs));
    }
    Ok(loaded_decoder)
}

fn join_vision_bucket_handles<'scope>(
    vision_handles: Vec<(usize, ScopedProgramHandle<'scope>)>,
) -> Result<Vec<LoadedVisionBucket>, InferenceEngineError> {
    let mut loaded_vision = Vec::with_capacity(vision_handles.len());
    for (slot_index, handle) in vision_handles {
        let program = handle
            .join()
            .expect("parallel ANE vision loader thread panicked")
            .map_err(run_error_to_fatal)?;
        loaded_vision.push((slot_index, program));
    }
    Ok(loaded_vision)
}

fn encode_request_images(
    loaded: &mut LoadedBonsaiAneModel,
    inference_request: &TextInferenceRequest,
) -> Result<Vec<u16>, InferenceEngineError> {
    if !inference_request.has_processed_visual_images() {
        return Ok(Vec::new());
    }
    let Some(vision_encoder) = loaded.vision_encoder.as_mut() else {
        return Err(InferenceEngineError::Fatal {
            reason: "pure Neural Engine bundle does not include a compiled vision tower".to_owned(),
        });
    };
    let mut combined_fp16 = Vec::new();
    for processed_image in inference_request.processed_visual_images() {
        let encoded = vision_encoder
            .encode_image_patches(
                &processed_image.pixel_values,
                processed_image.image_grid.height_patch_count as usize,
                processed_image.image_grid.width_patch_count as usize,
            )
            .map_err(run_error_to_fatal)?;
        combined_fp16.extend_from_slice(&encoded);
    }
    Ok(combined_fp16)
}

fn sampling_from_strategy(strategy: TextSamplingStrategy) -> (SamplingParameters, u64) {
    match strategy {
        TextSamplingStrategy::HighestLogit => (SamplingParameters::greedy(), 0),
        TextSamplingStrategy::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
            seed,
        } => {
            let resolved_seed = seed.unwrap_or_else(default_time_seed);
            (
                SamplingParameters {
                    temperature: f32::from(temperature_thousandths) / 1_000.0,
                    top_p: f32::from(top_p_thousandths) / 1_000.0,
                    top_k: usize::from(top_k),
                },
                resolved_seed,
            )
        }
    }
}

fn default_time_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |elapsed| elapsed.as_nanos() as u64)
}

fn run_error_to_fatal(
    error: neural_engine::decoder_run::run_error::DecoderRunError,
) -> InferenceEngineError {
    InferenceEngineError::Fatal {
        reason: error.to_string(),
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
