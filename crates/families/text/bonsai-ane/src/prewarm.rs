//! Background Core ML / Apple Neural Engine pre-specialization for packaged
//! Ternary-Bonsai bundles.
//!
//! Compiling `.mlmodelc` functions into macOS's `coreml_model_cache` and
//! `aned` hardware store ahead of time removes the 1-2 minute cold-start wait
//! from a user's first chat or image request while dropping every program as
//! soon as it finishes so zero memory stays resident.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use model_discovery::families::bonsai_ane::{
    BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER, BonsaiAneManifest,
};
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::decoder_run::run_error::DecoderRunError;
use neural_engine::decoder_run::stateful_decoder_stack::{
    LazyChunkBucketSpec, load_lazy_chunk_bucket_spec,
};
use neural_engine::decoder_run::vision_encoder_runner::{
    LazyVisionBucketSpec, load_lazy_vision_bucket_spec,
};
use neural_engine::documents::vision_tower::{
    vision_function_name_for_patches, vision_tower_function_interface,
};
use neural_engine::graph_interface::GraphInterface;

use crate::loader::{
    BonsaiAneLoadError, build_bucket_spec, output_head_interface_from_manifest,
    vision_tower_shape_from_manifest,
};

/// A single background Core ML specialization thread keeps prewarm quiet on
/// laptops and avoids saturating macOS's single `ANECompilerService` when a
/// live request arrives.
const DEFAULT_PREWARM_CONCURRENCY: usize = 1;
/// Highest context tier pre-specialized eagerly in the background. Shared via
/// `bonsai_ane_discovery` so the worker prewarm planner and daemon stamp
/// ledger stay locked to the exact same 32K tier ceiling.
pub(crate) const DEFAULT_PREWARM_MAX_CONTEXT_TIER: usize =
    BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER;

/// Summary returned once every Core ML program in a pure-ANE bundle has been
/// specialized into `coreml_model_cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BonsaiAnePrewarmSummary {
    pub compiled_program_count: usize,
    pub elapsed_millis: u64,
}

#[derive(Clone, Debug)]
pub(crate) enum PrewarmProgramTask {
    OutputHead {
        head_path: PathBuf,
        interface: GraphInterface,
    },
    DecoderBucket(LazyChunkBucketSpec),
    VisionBucket(LazyVisionBucketSpec),
}

/// Pre-specializes Core ML programs in `bundle_directory` (`output_head`, base
/// and long-context chunk × width buckets up to
/// `DEFAULT_PREWARM_MAX_CONTEXT_TIER`, and every vision-tower patch bucket)
/// into macOS's `coreml_model_cache`, dropping each program immediately after
/// load.
pub fn prewarm_bonsai_ane_bundle(
    bundle_directory: &Path,
) -> Result<BonsaiAnePrewarmSummary, BonsaiAneLoadError> {
    prewarm_bonsai_ane_bundle_with_concurrency(bundle_directory, DEFAULT_PREWARM_CONCURRENCY)
}

fn prewarm_bonsai_ane_bundle_with_concurrency(
    bundle_directory: &Path,
    max_concurrency: usize,
) -> Result<BonsaiAnePrewarmSummary, BonsaiAneLoadError> {
    let started_at = Instant::now();
    let manifest = BonsaiAneManifest::read_from_directory(bundle_directory)?;
    let tasks = collect_prewarm_program_tasks(bundle_directory, &manifest)?;
    run_prewarm_tasks_bounded(&tasks, max_concurrency)?;
    let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(BonsaiAnePrewarmSummary {
        compiled_program_count: tasks.len(),
        elapsed_millis,
    })
}

/// Builds every Core ML program load needed to make `bundle_directory` warm
/// across startup (`output_head` + base-tier `reply_1`), base-tier multi-token
/// prefill (`prompt_128`, `prompt_32`, ...), optional vision buckets, and any
/// higher context tiers up to `DEFAULT_PREWARM_MAX_CONTEXT_TIER` (32K).
pub(crate) fn collect_prewarm_program_tasks(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Result<Vec<PrewarmProgramTask>, BonsaiAneLoadError> {
    collect_prewarm_program_tasks_up_to_tier(
        bundle_directory,
        manifest,
        DEFAULT_PREWARM_MAX_CONTEXT_TIER,
    )
}

pub(crate) fn collect_prewarm_program_tasks_up_to_tier(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    max_context_tier: usize,
) -> Result<Vec<PrewarmProgramTask>, BonsaiAneLoadError> {
    let mut tasks = Vec::new();
    tasks.push(PrewarmProgramTask::OutputHead {
        head_path: bundle_directory.join(&manifest.output_head_file),
        interface: output_head_interface_from_manifest(manifest)?,
    });
    let ordered_widths = ordered_prewarm_widths(&manifest.function_widths);
    let context_tiers = manifest.effective_context_tiers();
    let base_tier_slots = manifest.effective_bank_slots();
    // Warm the base 8K tier (`reply_1`, `prompt_128`, `prompt_32`) and vision
    // ahead of higher context tiers so even an interrupted background prewarm
    // leaves standard <= 8K chat and image requests instant.
    append_decoder_tier_tasks(
        &mut tasks,
        bundle_directory,
        manifest,
        base_tier_slots,
        &ordered_widths,
    )?;
    if let Some(vision) = &manifest.vision {
        append_vision_tasks(&mut tasks, bundle_directory, vision)?;
    }
    for &tier_slots in &context_tiers {
        if tier_slots == base_tier_slots || tier_slots > max_context_tier {
            continue;
        }
        append_decoder_tier_tasks(
            &mut tasks,
            bundle_directory,
            manifest,
            tier_slots,
            &ordered_widths,
        )?;
    }
    Ok(tasks)
}

fn append_decoder_tier_tasks(
    tasks: &mut Vec<PrewarmProgramTask>,
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    tier_slots: usize,
    ordered_widths: &[usize],
) -> Result<(), BonsaiAneLoadError> {
    for &token_count in ordered_widths {
        for chunk_entry in &manifest.chunks {
            let bucket_spec = build_bucket_spec(
                bundle_directory,
                manifest,
                chunk_entry,
                tier_slots,
                token_count,
            )?;
            tasks.push(PrewarmProgramTask::DecoderBucket(bucket_spec));
        }
    }
    Ok(())
}

fn append_vision_tasks(
    tasks: &mut Vec<PrewarmProgramTask>,
    bundle_directory: &Path,
    vision: &model_discovery::families::bonsai_ane::BonsaiAneVisionManifest,
) -> Result<(), BonsaiAneLoadError> {
    let vision_path = bundle_directory.join(&vision.vision_tower_file);
    let vision_shape = vision_tower_shape_from_manifest(vision);
    for &patch_count in &vision.patch_buckets {
        let interface =
            vision_tower_function_interface(vision_shape, patch_count).map_err(|error| {
                BonsaiAneLoadError::DecoderRun(DecoderRunError::Vision(error.to_string()))
            })?;
        tasks.push(PrewarmProgramTask::VisionBucket(LazyVisionBucketSpec {
            vision_tower_path: vision_path.clone(),
            function_name: vision_function_name_for_patches(patch_count),
            interface,
            compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
        }));
    }
    Ok(())
}

fn ordered_prewarm_widths(function_widths: &[usize]) -> Vec<usize> {
    let mut widths = Vec::with_capacity(function_widths.len());
    if function_widths.contains(&1) {
        widths.push(1);
    }
    let mut multi_token: Vec<usize> = function_widths
        .iter()
        .copied()
        .filter(|&width| width != 1)
        .collect();
    multi_token.sort_by_key(|&width| std::cmp::Reverse(width));
    multi_token.dedup();
    widths.extend(multi_token);
    widths
}

fn run_prewarm_tasks_bounded(
    tasks: &[PrewarmProgramTask],
    max_concurrency: usize,
) -> Result<(), BonsaiAneLoadError> {
    if tasks.is_empty() {
        return Ok(());
    }
    let worker_count = max_concurrency.max(1).min(tasks.len());
    let next_task_index = AtomicUsize::new(0);
    let has_failed = AtomicBool::new(false);
    let recorded_error: Mutex<Option<BonsaiAneLoadError>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _worker_index in 0..worker_count {
            scope.spawn(|| {
                run_prewarm_worker(tasks, &next_task_index, &has_failed, &recorded_error);
            });
        }
    });

    if let Some(load_error) = recorded_error.into_inner().ok().flatten() {
        return Err(load_error);
    }
    Ok(())
}

fn run_prewarm_worker(
    tasks: &[PrewarmProgramTask],
    next_task_index: &AtomicUsize,
    has_failed: &AtomicBool,
    recorded_error: &Mutex<Option<BonsaiAneLoadError>>,
) {
    while !has_failed.load(Ordering::Acquire) {
        let task_index = next_task_index.fetch_add(1, Ordering::Relaxed);
        let Some(task) = tasks.get(task_index) else {
            return;
        };
        if let Err(task_error) = execute_prewarm_task(task) {
            has_failed.store(true, Ordering::Release);
            if let Ok(mut error_slot) = recorded_error.lock()
                && error_slot.is_none()
            {
                *error_slot = Some(task_error);
            }
            return;
        }
    }
}

fn execute_prewarm_task(task: &PrewarmProgramTask) -> Result<(), BonsaiAneLoadError> {
    match task {
        PrewarmProgramTask::OutputHead {
            head_path,
            interface,
        } => {
            let compiled_program = CoreMlGraphProgram::load(
                head_path,
                interface.clone(),
                CoreMlComputeUnits::CpuAndNeuralEngine,
            )?;
            drop(compiled_program);
        }
        PrewarmProgramTask::DecoderBucket(spec) => {
            let compiled_program = load_lazy_chunk_bucket_spec(spec)?;
            drop(compiled_program);
        }
        PrewarmProgramTask::VisionBucket(spec) => {
            let compiled_program = load_lazy_vision_bucket_spec(spec)?;
            drop(compiled_program);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "prewarm_tests.rs"]
mod tests;
