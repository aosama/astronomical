//! Parallel lazy Core ML bucket preparation and pure-ANE vision encoding for
//! incoming requests.
//!
//! Separated from request execution so `engine.rs` stays focused on prefill and
//! decode orchestration while cold `coreml_model_cache` specialization runs
//! decoder and vision buckets concurrently.

use engine_core::inference_engine::{InferenceEngineError, LoadProgressReporter};
use neural_engine::{
    core_ml::CoreMlGraphProgram,
    decoder_run::{
        run_error::DecoderRunError,
        stateful_decoder_stack::{LazyChunkBucketSpec, load_lazy_chunk_bucket_spec},
        vision_encoder_runner::{LazyVisionBucketSpec, load_lazy_vision_bucket_spec},
    },
};
use text_generation::TextInferenceRequest;

use crate::loader::{BundleLoadProgress, LoadedBonsaiAneModel};
use crate::prompt_cache_layout::{
    count_image_pad_tokens, plan_prefill_stop_positions, plan_visual_causal_inputs,
};
use crate::prompt_cache_session::{BonsaiAnePromptCacheSession, BonsaiAneRequestCacheState};

type LoadedDecoderBucket = (usize, Vec<CoreMlGraphProgram>);
type LoadedVisionBucket = (usize, CoreMlGraphProgram);
type ScopedProgramHandle<'scope> =
    std::thread::ScopedJoinHandle<'scope, Result<CoreMlGraphProgram, DecoderRunError>>;

/// Coordinates `astro_ssd_prompt_cache` lookup, parallel cold-bucket
/// specialization, and SSD prefix restore so an `astro_ssd_prompt_cache` hit
/// skips compiling lower tiers (and skips compiling the vision tower when all
/// images are already restored) while still compiling the target tier's
/// buckets before `begin_state_restore`.
pub(crate) fn prepare_state_and_buckets_for_request(
    prompt_cache: Option<&mut BonsaiAnePromptCacheSession>,
    loaded: &mut LoadedBonsaiAneModel,
    inference_request: &TextInferenceRequest,
    target_context_tokens: usize,
    total_image_pad_tokens: usize,
    progress: Option<&LoadProgressReporter>,
) -> Result<(Option<BonsaiAneRequestCacheState>, usize, Vec<usize>), InferenceEngineError> {
    let Some(cache_session) = prompt_cache else {
        return prepare_uncached_request_state(
            loaded,
            inference_request,
            target_context_tokens,
            progress,
        );
    };
    let prompt_tokens = inference_request.input_token_ids();
    let block_token_count = cache_session.block_token_count();
    let block_causal_inputs = plan_visual_causal_inputs(inference_request, block_token_count)?;
    let pinned_offsets = inference_request.pinned_prefix_token_offsets().to_vec();
    let lookup_result = cache_session.lookup_prefix(prompt_tokens, &block_causal_inputs);
    let planned_restored = lookup_result.restored_token_count();
    let planned_stops = plan_prefill_stop_positions(
        planned_restored,
        prompt_tokens.len(),
        Some(block_token_count),
        &pinned_offsets,
    );
    let planned_needs_vision = inference_request.has_processed_visual_images()
        && count_image_pad_tokens(
            &prompt_tokens[..planned_restored],
            inference_request.image_pad_token_id(),
        ) < total_image_pad_tokens;
    prepare_cold_buckets_in_parallel(
        loaded,
        inference_request,
        planned_restored,
        &planned_stops,
        planned_needs_vision,
        progress,
    )?;
    let cache_state = cache_session.apply_lookup_to_stack(
        inference_request.request_id(),
        prompt_tokens,
        block_causal_inputs,
        pinned_offsets,
        &lookup_result,
        target_context_tokens,
        &mut loaded.stack,
    )?;
    let actual_restored = cache_state.restored_token_count;
    let actual_stops = cache_state.stop_positions.clone();
    // If a block vanished between lookup and disk read, prepare any lower-tier
    // or vision buckets that the optimistic hit plan skipped.
    if planned_restored > 0 && actual_restored == 0 {
        prepare_cold_buckets_in_parallel(
            loaded,
            inference_request,
            0,
            &actual_stops,
            inference_request.has_processed_visual_images(),
            progress,
        )?;
    }
    Ok((Some(cache_state), actual_restored, actual_stops))
}

fn prepare_uncached_request_state(
    loaded: &mut LoadedBonsaiAneModel,
    inference_request: &TextInferenceRequest,
    target_context_tokens: usize,
    progress: Option<&LoadProgressReporter>,
) -> Result<(Option<BonsaiAneRequestCacheState>, usize, Vec<usize>), InferenceEngineError> {
    let prompt_len = inference_request.input_token_ids().len();
    loaded.stack.restart().map_err(run_error_to_fatal)?;
    let stop_positions = vec![prompt_len];
    prepare_cold_buckets_in_parallel(
        loaded,
        inference_request,
        0,
        &stop_positions,
        inference_request.has_processed_visual_images(),
        progress,
    )?;
    loaded
        .stack
        .prepare_for_target_context(target_context_tokens)
        .map_err(run_error_to_fatal)?;
    Ok((None, 0, stop_positions))
}

/// Compiles every unloaded ANE bucket required to prefill from `start_position`
/// through `stop_positions` (plus any cold vision-tower patch buckets when
/// `needs_vision_encoding` is true) concurrently in one thread scope.
///
/// Serial lazy loading across vision + `prompt_128` + `prompt_32` took ~60s on
/// a cold `coreml_model_cache`; running them in parallel cuts cold first-prompt
/// specialization by >2x while doing zero work when all needed buckets are
/// already resident or skipped by an `astro_ssd_prompt_cache` hit.
pub(crate) fn prepare_cold_buckets_in_parallel(
    loaded: &mut LoadedBonsaiAneModel,
    inference_request: &TextInferenceRequest,
    start_position: usize,
    stop_positions: &[usize],
    needs_vision_encoding: bool,
    progress: Option<&LoadProgressReporter>,
) -> Result<(), InferenceEngineError> {
    let needed_tier_buckets = loaded
        .stack
        .required_buckets_for_prompt_stops(start_position, stop_positions);
    let pending_decoder_buckets = loaded
        .stack
        .unloaded_bucket_specs_for_tier_widths(&needed_tier_buckets)
        .map_err(run_error_to_fatal)?;
    let pending_vision_buckets = if needs_vision_encoding {
        collect_pending_vision_buckets(loaded, inference_request)?
    } else {
        Vec::new()
    };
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

/// Encodes every processed image in `inference_request` through the pure-ANE
/// vision tower into contiguous row-major fp16 visual token embeddings.
pub(crate) fn encode_request_images(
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

pub(crate) fn run_error_to_fatal(error: DecoderRunError) -> InferenceEngineError {
    InferenceEngineError::Fatal {
        reason: error.to_string(),
    }
}
