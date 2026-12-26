//! Bounded parallel Core ML bucket preparation and pure-ANE vision encoding
//! for model startup and incoming requests (issues #3511, #3513).
//!
//! Compiles base-tier text prefill buckets (`prompt_128`, `prompt_32`, ...)
//! during model load and promoted-tier / vision buckets on demand with bounded
//! parallelism (`<= MAX_PARALLEL_ANE_LOAD_THREADS`) and live progress. DFlash2
//! speculative programs are warmed asynchronously in `speculative_warmup.rs`
//! so startup stays fast and never blocks or freezes generation.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use engine_core::inference_engine::{InferenceEngineError, LoadProgressReporter};
use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::decoder_run::run_error::DecoderRunError;
use neural_engine::decoder_run::stateful_decoder_stack::{
    LazyChunkBucketSpec, load_lazy_chunk_bucket_spec,
};
use neural_engine::decoder_run::vision_encoder_runner::{
    LazyVisionBucketSpec, load_lazy_vision_bucket_spec,
};
use text_generation::TextInferenceRequest;

use crate::loader::{
    BonsaiAneLoadError, BundleLoadProgress, LoadedBonsaiAneModel, synchronous_startup_prefill_width,
};
use crate::prompt_cache_layout::{
    count_image_pad_tokens, plan_prefill_stop_positions, plan_visual_causal_inputs,
};
use crate::prompt_cache_session::{BonsaiAnePromptCacheSession, BonsaiAneRequestCacheState};

/// Caps simultaneous Core ML specializations so cold compilation saturates ANE
/// without stalling `ANECompilerService` or spiking unified memory on 4B/9B.
const MAX_PARALLEL_ANE_LOAD_THREADS: usize = 4;

enum CompilationWorkItem {
    DecoderChunk {
        group_index: usize,
        chunk_index: usize,
        spec: LazyChunkBucketSpec,
    },
    VisionBucket {
        slot_index: usize,
        spec: LazyVisionBucketSpec,
    },
}

enum CompletedWorkItem {
    DecoderChunk {
        group_index: usize,
        chunk_index: usize,
        program: CoreMlGraphProgram,
    },
    VisionBucket {
        slot_index: usize,
        program: CoreMlGraphProgram,
    },
}

struct PendingCompilationPlan {
    decoder_bucket_indices: Vec<(usize, usize)>,
    work_items: Vec<CompilationWorkItem>,
}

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

/// Compiles the smallest startup-tier (`default_startup_tier_slots`, `16K`
/// when declared) multi-token prefill bucket (`prompt_32`) during initial model
/// load using the caller's progress tracker so `0..=16,384`-token conversations
/// have fast multi-token prefill with zero mid-conversation tier recompilation
/// (issues #3511, #3515, #3538).
pub(crate) fn prepare_base_tier_prefill_units(
    loaded: &mut LoadedBonsaiAneModel,
    load_progress: &BundleLoadProgress<'_>,
) -> Result<(), BonsaiAneLoadError> {
    let Some(startup_width) = synchronous_startup_prefill_width(&loaded.manifest.function_widths)
    else {
        return Ok(());
    };
    let startup_tier = loaded.manifest.default_startup_tier_slots();
    let plan = build_compilation_plan(loaded, &[(startup_tier, startup_width)], Vec::new())?;
    execute_and_install_plan(loaded, plan, load_progress)
}

/// Compiles every unloaded ANE bucket required to prefill from `start_position`
/// through `stop_positions` without stalling on wider buckets (`prompt_128`)
/// when a multi-token prefill bucket (`prompt_32`) is already resident for that
/// tier, scheduling any wider buckets asynchronously instead.
pub(crate) fn prepare_cold_buckets_in_parallel(
    loaded: &mut LoadedBonsaiAneModel,
    inference_request: &TextInferenceRequest,
    start_position: usize,
    stop_positions: &[usize],
    needs_vision_encoding: bool,
    progress: Option<&LoadProgressReporter>,
) -> Result<(), InferenceEngineError> {
    loaded.poll_background_speculative_warmup();
    let raw_needed_buckets = loaded
        .stack
        .required_buckets_for_prompt_stops(start_position, stop_positions);
    let highest_needed_tier = raw_needed_buckets
        .iter()
        .map(|&(tier_slots, _)| tier_slots)
        .max()
        .unwrap_or_else(|| loaded.stack.active_tier_slots());
    loaded.compiler_gate.note_active_tier(highest_needed_tier);
    let (synchronous_buckets, background_tiers) =
        partition_synchronous_and_background_tier_buckets(loaded, &raw_needed_buckets);
    let pending_vision_buckets = if needs_vision_encoding {
        collect_pending_vision_buckets(loaded, inference_request)?
    } else {
        Vec::new()
    };
    let plan = build_compilation_plan(loaded, &synchronous_buckets, pending_vision_buckets)
        .map_err(load_error_to_fatal)?;
    let total_units = u32::try_from(plan.work_items.len()).unwrap_or(u32::MAX);
    if total_units > 0 {
        let _foreground_guard = loaded
            .compiler_gate
            .enter_foreground_compile(highest_needed_tier);
        let compilation_progress = BundleLoadProgress::new(progress, total_units);
        compilation_progress.emit_started();
        execute_and_install_plan(loaded, plan, &compilation_progress)
            .map_err(load_error_to_fatal)?;
    }
    for tier_slots in background_tiers {
        loaded.schedule_background_speculative_warmup(tier_slots);
    }
    Ok(())
}

fn partition_synchronous_and_background_tier_buckets(
    loaded: &LoadedBonsaiAneModel,
    needed_tier_buckets: &[(usize, usize)],
) -> (Vec<(usize, usize)>, BTreeSet<usize>) {
    let startup_width = synchronous_startup_prefill_width(&loaded.manifest.function_widths);
    let mut sync_buckets = Vec::new();
    let mut background_tiers = BTreeSet::new();
    for &(tier_slots, width) in needed_tier_buckets {
        if width == 1 {
            sync_buckets.push((tier_slots, 1));
            continue;
        }
        if loaded
            .stack
            .has_resident_multi_token_bucket_for_tier(tier_slots)
        {
            background_tiers.insert(tier_slots);
            continue;
        }
        if Some(width) == startup_width {
            sync_buckets.push((tier_slots, width));
        } else {
            if let Some(min_multi_width) = startup_width {
                sync_buckets.push((tier_slots, min_multi_width));
            }
            background_tiers.insert(tier_slots);
        }
    }
    (sync_buckets, background_tiers)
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

fn build_compilation_plan(
    loaded: &LoadedBonsaiAneModel,
    needed_tier_widths: &[(usize, usize)],
    pending_vision_buckets: Vec<(usize, LazyVisionBucketSpec)>,
) -> Result<PendingCompilationPlan, BonsaiAneLoadError> {
    let pending_decoder = loaded
        .stack
        .unloaded_bucket_specs_for_tier_widths(needed_tier_widths)?;
    let mut decoder_bucket_indices = Vec::with_capacity(pending_decoder.len());
    let mut work_items = Vec::new();
    for (group_index, (bucket_index, specs)) in pending_decoder.into_iter().enumerate() {
        decoder_bucket_indices.push((bucket_index, specs.len()));
        for (chunk_index, spec) in specs.into_iter().enumerate() {
            work_items.push(CompilationWorkItem::DecoderChunk {
                group_index,
                chunk_index,
                spec,
            });
        }
    }
    for (slot_index, spec) in pending_vision_buckets {
        work_items.push(CompilationWorkItem::VisionBucket { slot_index, spec });
    }
    Ok(PendingCompilationPlan {
        decoder_bucket_indices,
        work_items,
    })
}

fn execute_and_install_plan(
    loaded: &mut LoadedBonsaiAneModel,
    plan: PendingCompilationPlan,
    progress: &BundleLoadProgress<'_>,
) -> Result<(), BonsaiAneLoadError> {
    if plan.work_items.is_empty() {
        return Ok(());
    }
    let completed = run_work_items_bounded(&plan.work_items, progress)?;
    install_completed_work_items(loaded, &plan.decoder_bucket_indices, completed)
}

fn run_work_items_bounded(
    work_items: &[CompilationWorkItem],
    progress: &BundleLoadProgress<'_>,
) -> Result<Vec<CompletedWorkItem>, BonsaiAneLoadError> {
    let worker_count = MAX_PARALLEL_ANE_LOAD_THREADS.min(work_items.len()).max(1);
    let next_index = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_error: Mutex<Option<BonsaiAneLoadError>> = Mutex::new(None);
    let results: Mutex<Vec<CompletedWorkItem>> = Mutex::new(Vec::with_capacity(work_items.len()));

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                drain_work_queue(
                    work_items,
                    &next_index,
                    &failed,
                    &first_error,
                    &results,
                    progress,
                );
            });
        }
    });

    if let Some(err) = first_error.into_inner().ok().flatten() {
        return Err(err);
    }
    Ok(results.into_inner().expect("work results mutex poisoned"))
}

fn drain_work_queue(
    work_items: &[CompilationWorkItem],
    next_index: &AtomicUsize,
    failed: &AtomicBool,
    first_error: &Mutex<Option<BonsaiAneLoadError>>,
    results: &Mutex<Vec<CompletedWorkItem>>,
    progress: &BundleLoadProgress<'_>,
) {
    while !failed.load(Ordering::Acquire) {
        let index = next_index.fetch_add(1, Ordering::Relaxed);
        let Some(item) = work_items.get(index) else {
            return;
        };
        match execute_single_work_item(item) {
            Ok(done) => {
                if let Ok(mut guard) = results.lock() {
                    guard.push(done);
                }
                progress.mark_unit_completed();
            }
            Err(err) => {
                failed.store(true, Ordering::Release);
                if let Ok(mut guard) = first_error.lock()
                    && guard.is_none()
                {
                    *guard = Some(err);
                }
                return;
            }
        }
    }
}

fn execute_single_work_item(
    item: &CompilationWorkItem,
) -> Result<CompletedWorkItem, BonsaiAneLoadError> {
    match item {
        CompilationWorkItem::DecoderChunk {
            group_index,
            chunk_index,
            spec,
        } => Ok(CompletedWorkItem::DecoderChunk {
            group_index: *group_index,
            chunk_index: *chunk_index,
            program: load_lazy_chunk_bucket_spec(spec)?,
        }),
        CompilationWorkItem::VisionBucket { slot_index, spec } => {
            Ok(CompletedWorkItem::VisionBucket {
                slot_index: *slot_index,
                program: load_lazy_vision_bucket_spec(spec)?,
            })
        }
    }
}

fn install_completed_work_items(
    loaded: &mut LoadedBonsaiAneModel,
    decoder_bucket_indices: &[(usize, usize)],
    completed: Vec<CompletedWorkItem>,
) -> Result<(), BonsaiAneLoadError> {
    let mut decoder_groups: Vec<Vec<Option<CoreMlGraphProgram>>> = decoder_bucket_indices
        .iter()
        .map(|&(_, chunk_count)| (0..chunk_count).map(|_| None).collect())
        .collect();
    let mut vision_programs = Vec::new();
    for item in completed {
        match item {
            CompletedWorkItem::DecoderChunk {
                group_index,
                chunk_index,
                program,
            } => decoder_groups[group_index][chunk_index] = Some(program),
            CompletedWorkItem::VisionBucket {
                slot_index,
                program,
            } => vision_programs.push((slot_index, program)),
        }
    }
    for ((bucket_index, _), group) in decoder_bucket_indices.iter().zip(decoder_groups) {
        let programs: Vec<CoreMlGraphProgram> = group.into_iter().flatten().collect();
        loaded
            .stack
            .install_loaded_bucket(*bucket_index, programs)?;
    }
    if let Some(vision_encoder) = loaded.vision_encoder.as_mut() {
        for (slot_index, program) in vision_programs {
            vision_encoder.install_loaded_bucket(slot_index, program);
        }
    }
    Ok(())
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

fn load_error_to_fatal(error: BonsaiAneLoadError) -> InferenceEngineError {
    InferenceEngineError::Fatal {
        reason: error.to_string(),
    }
}

pub(crate) fn run_error_to_fatal(error: DecoderRunError) -> InferenceEngineError {
    InferenceEngineError::Fatal {
        reason: error.to_string(),
    }
}
