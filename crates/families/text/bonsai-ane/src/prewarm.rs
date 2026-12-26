//! Cache-budget-aware background Core ML / Apple Neural Engine pre-specialization
//! for packaged Ternary-Bonsai bundles (issue #3515).
//!
//! macOS's `aned` daemon enforces an approximately 3.5–4.0 GB per-application
//! compiled `.hwx` cache ceiling. Pre-specializing multi-tier or multi-chunk
//! sets beyond that ceiling self-evicts `reply_1` and evicts smaller bundles.
//! This module sweeps orphaned `.tmp.<pid>_*.bundle` staging folders, estimates
//! a bundle's base-tier startup `.hwx` footprint (`output_head:main`, `reply_1`,
//! and the smallest multi-token prefill width), skips bundles that exceed the
//! `aned` cache budget, and pre-specializes only the cache-fitting startup set.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use model_discovery::families::bonsai_ane::BonsaiAneManifest;
use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::decoder_run::dflash_drafter_runner::DFlashDrafterRunner;
use neural_engine::decoder_run::stateful_decoder_stack::{
    LazyChunkBucketSpec, LazyOutputHeadFunctionSpec, load_lazy_chunk_bucket_spec,
    load_lazy_output_head_function_spec,
};
use neural_engine::documents::dflash_drafter::DFlashDrafterShape;
use neural_engine::graph_interface::GraphInterface;

use crate::coreml_cache_hygiene::sweep_current_app_orphaned_e5_staging_bundles;
use crate::dflash_speculation::drafter_shape_from_manifest;
use crate::loader::{
    BonsaiAneLoadError, build_chunk_function_spec, build_speculative_head_specs,
    output_head_interface_from_manifest, synchronous_startup_prefill_width,
};

/// A single background Core ML specialization thread keeps prewarm quiet on
/// laptops and avoids saturating macOS's single `ANECompilerService`.
const DEFAULT_PREWARM_CONCURRENCY: usize = 1;

/// Conservative `aned` compiled-program disk-cache budget in binary bytes
/// (`3.5 GB` = `3,758,096,384` bytes, issues #3515, #3547).
///
/// Empirically measured on macOS: `aned` maintains a global ~3.5–4.0 GB
/// compiled `.hwx` LRU cache across the host. Pre-specializing a bundle whose
/// base startup working set exceeds this ceiling onto disk alone self-evicts
/// its own `reply_1` chunks; larger bundles are instead kept warm in memory
/// inside the serving worker's `ParkedZeroGpuRuntime` pool.
pub(crate) const ANED_PER_APP_CACHE_BUDGET_BYTES: u64 = (7 * (1_u64 << 30)) / 2;

/// Headroom-leaving `aned` budget (`3.25 GB` = `3,489,660,928` bytes) required
/// before background warmup compiles optional wider `prompt_128` buckets on top
/// of synchronous startup and bundled DFlash2 programs (issue #3547).
pub(crate) const ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES: u64 = 13 * (1_u64 << 28);

/// Summary returned once cache-fitting startup (and DFlash2, when within budget)
/// programs in a pure-ANE bundle have been specialized into `coreml_model_cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BonsaiAnePrewarmSummary {
    pub compiled_program_count: usize,
    pub estimated_cached_bytes: u64,
    pub skipped_over_budget: bool,
    pub elapsed_millis: u64,
}

#[derive(Clone, Debug)]
pub(crate) enum PrewarmProgramTask {
    OutputHead {
        head_path: PathBuf,
        interface: GraphInterface,
    },
    OutputHeadFunction(LazyOutputHeadFunctionSpec),
    DecoderBucket(LazyChunkBucketSpec),
    Drafter {
        drafter_path: PathBuf,
        drafter_shape: DFlashDrafterShape,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct BudgetedPrewarmPlan {
    pub(crate) tasks: Vec<PrewarmProgramTask>,
    pub(crate) estimated_cached_bytes: u64,
    pub(crate) skipped_over_budget: bool,
}

/// Pre-specializes cache-fitting base-tier startup Core ML programs in
/// `bundle_directory` into macOS's `coreml_model_cache`, dropping each program
/// immediately after load so zero memory stays resident.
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
    let _ = sweep_current_app_orphaned_e5_staging_bundles();
    let manifest = BonsaiAneManifest::read_from_directory(bundle_directory)?;
    let plan = collect_budgeted_prewarm_plan(
        bundle_directory,
        &manifest,
        ANED_PER_APP_CACHE_BUDGET_BYTES,
    )?;
    if plan.skipped_over_budget {
        let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let startup_bytes = estimate_startup_aned_footprint_bytes(bundle_directory, &manifest);
        tracing::info!(
            model_name = %manifest.model_name,
            estimated_gb = format_args!("{:.2}", startup_bytes as f64 / (1_u64 << 30) as f64),
            budget_gb = format_args!(
                "{:.2}",
                ANED_PER_APP_CACHE_BUDGET_BYTES as f64 / (1_u64 << 30) as f64
            ),
            "skipping background Neural Engine prewarm because base startup footprint exceeds macOS aned per-app cache ceiling"
        );
        return Ok(BonsaiAnePrewarmSummary {
            compiled_program_count: 0,
            estimated_cached_bytes: 0,
            skipped_over_budget: true,
            elapsed_millis,
        });
    }
    run_prewarm_tasks_bounded(&plan.tasks, max_concurrency)?;
    let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(BonsaiAnePrewarmSummary {
        compiled_program_count: plan.tasks.len(),
        estimated_cached_bytes: plan.estimated_cached_bytes,
        skipped_over_budget: false,
        elapsed_millis,
    })
}

/// Estimates the compiled `.hwx` cache footprint of synchronous startup tasks
/// (`output_head:main`, `reply_1`, and `synchronous_startup_prefill_width`)
/// from each `.mlmodelc/weights/weight.bin` file on disk.
#[must_use]
pub(crate) fn estimate_startup_aned_footprint_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> u64 {
    let (head_weights, chunk_weights_sum) =
        head_and_chunks_weight_bytes(bundle_directory, manifest);
    let startup_width_count =
        1_u64 + u64::from(synchronous_startup_prefill_width(&manifest.function_widths).is_some());
    head_weights.saturating_add(chunk_weights_sum.saturating_mul(startup_width_count))
}

fn head_and_chunks_weight_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> (u64, u64) {
    let head_weights = modelc_weight_bytes(&bundle_directory.join(&manifest.output_head_file));
    let chunk_weights_sum = manifest
        .chunks
        .iter()
        .map(|chunk| modelc_weight_bytes(&bundle_directory.join(&chunk.file_name)))
        .sum();
    (head_weights, chunk_weights_sum)
}

fn modelc_weight_bytes(modelc_directory: &Path) -> u64 {
    std::fs::metadata(modelc_directory.join("weights").join("weight.bin"))
        .map_or(0, |meta| meta.len())
}

/// Estimates the additional `.hwx` cache footprint of optional wider
/// multi-token prefill buckets beyond `synchronous_startup_prefill_width`
/// (typically `prompt_128`).
#[must_use]
pub(crate) fn estimate_wider_prefill_aned_footprint_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> u64 {
    let sync_width = synchronous_startup_prefill_width(&manifest.function_widths);
    let wider_width_count = manifest
        .function_widths
        .iter()
        .copied()
        .filter(|&width| width > 1 && Some(width) != sync_width)
        .collect::<std::collections::BTreeSet<_>>()
        .len() as u64;
    if wider_width_count == 0 {
        return 0;
    }
    let (_, chunk_weights_sum) = head_and_chunks_weight_bytes(bundle_directory, manifest);
    chunk_weights_sum.saturating_mul(wider_width_count)
}

/// Returns `true` only when compiling optional wider prefill buckets
/// (`prompt_128`) on top of synchronous startup and bundled DFlash2 programs
/// still fits inside [`ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES`] so background
/// warmup never evicts `output_head:main` or `reply_1` from `aned` (issue #3547).
#[must_use]
pub(crate) fn should_warm_wider_prefill_buckets(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> bool {
    let wider_bytes = estimate_wider_prefill_aned_footprint_bytes(bundle_directory, manifest);
    if wider_bytes == 0 {
        return false;
    }
    let startup_bytes = estimate_startup_aned_footprint_bytes(bundle_directory, manifest);
    let dflash_bytes =
        estimate_dflash_aned_footprint_bytes(bundle_directory, manifest).unwrap_or(0);
    startup_bytes
        .saturating_add(dflash_bytes)
        .saturating_add(wider_bytes)
        <= ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES
}

/// Estimates the additional `.hwx` cache footprint of bundled DFlash2
/// (`drafter.mlmodelc`, `output_head:{verify_<W>,draft_<W-1>}`, and startup-tier
/// chunk `verify_<W>`).
#[must_use]
pub(crate) fn estimate_dflash_aned_footprint_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Option<u64> {
    let drafter = manifest.drafter.as_ref()?;
    let drafter_weights = modelc_weight_bytes(&bundle_directory.join(&drafter.drafter_file));
    let (head_weights, chunk_weights_sum) =
        head_and_chunks_weight_bytes(bundle_directory, manifest);
    Some(
        drafter_weights
            .saturating_add(head_weights.saturating_mul(2))
            .saturating_add(chunk_weights_sum),
    )
}

/// Builds a budget-fitting pre-specialization plan up to `budget_bytes`:
/// admits synchronous startup (`output_head:main`, `reply_1`, `prompt_32`) when
/// it fits inside `budget_bytes`, then greedily appends bundled DFlash2
/// (`drafter` + speculative heads + startup-tier `verify_<W>`) when the
/// combined footprint also fits inside `budget_bytes` (issue #3543).
pub(crate) fn collect_budgeted_prewarm_plan(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
    budget_bytes: u64,
) -> Result<BudgetedPrewarmPlan, BonsaiAneLoadError> {
    let startup_bytes = estimate_startup_aned_footprint_bytes(bundle_directory, manifest);
    if startup_bytes > budget_bytes {
        return Ok(BudgetedPrewarmPlan {
            tasks: Vec::new(),
            estimated_cached_bytes: 0,
            skipped_over_budget: true,
        });
    }
    let mut tasks = collect_startup_prewarm_tasks(bundle_directory, manifest)?;
    let mut estimated_cached_bytes = startup_bytes;
    if let Some(dflash_bytes) = estimate_dflash_aned_footprint_bytes(bundle_directory, manifest)
        && estimated_cached_bytes.saturating_add(dflash_bytes) <= budget_bytes
    {
        tasks.extend(collect_dflash_prewarm_tasks(bundle_directory, manifest)?);
        estimated_cached_bytes = estimated_cached_bytes.saturating_add(dflash_bytes);
    }
    Ok(BudgetedPrewarmPlan {
        tasks,
        estimated_cached_bytes,
        skipped_over_budget: false,
    })
}

fn collect_dflash_prewarm_tasks(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Result<Vec<PrewarmProgramTask>, BonsaiAneLoadError> {
    let Some(drafter) = manifest.drafter.as_ref() else {
        return Ok(Vec::new());
    };
    let mut tasks = Vec::new();
    tasks.push(PrewarmProgramTask::Drafter {
        drafter_path: bundle_directory.join(&drafter.drafter_file),
        drafter_shape: drafter_shape_from_manifest(drafter),
    });
    let (verify_head, draft_head) =
        build_speculative_head_specs(bundle_directory, manifest, drafter.block_size)?;
    tasks.push(PrewarmProgramTask::OutputHeadFunction(verify_head));
    tasks.push(PrewarmProgramTask::OutputHeadFunction(draft_head));
    let startup_tier_slots = manifest.default_startup_tier_slots();
    for (chunk_index, chunk_entry) in manifest.chunks.iter().enumerate() {
        let verify_spec = build_chunk_function_spec(
            bundle_directory,
            manifest,
            chunk_index,
            chunk_entry,
            startup_tier_slots,
            drafter.block_size,
            true,
        )?;
        tasks.push(PrewarmProgramTask::DecoderBucket(verify_spec));
    }
    Ok(tasks)
}

/// Collects only the synchronous default startup-tier programs
/// (`output_head:main`, `reply_1`, and `synchronous_startup_prefill_width` at
/// `manifest.default_startup_tier_slots()`) so background prewarm matches live
/// startup (`16K` when declared) without overflowing `aned`'s `.hwx` cache.
pub(crate) fn collect_startup_prewarm_tasks(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Result<Vec<PrewarmProgramTask>, BonsaiAneLoadError> {
    let mut tasks = Vec::new();
    tasks.push(PrewarmProgramTask::OutputHead {
        head_path: bundle_directory.join(&manifest.output_head_file),
        interface: output_head_interface_from_manifest(manifest)?,
    });
    let mut startup_widths = vec![1_usize];
    if let Some(prefill_width) = synchronous_startup_prefill_width(&manifest.function_widths) {
        startup_widths.push(prefill_width);
    }
    let startup_tier_slots = manifest.default_startup_tier_slots();
    for &token_count in &startup_widths {
        for (chunk_index, chunk_entry) in manifest.chunks.iter().enumerate() {
            let bucket_spec = build_chunk_function_spec(
                bundle_directory,
                manifest,
                chunk_index,
                chunk_entry,
                startup_tier_slots,
                token_count,
                false,
            )?;
            tasks.push(PrewarmProgramTask::DecoderBucket(bucket_spec));
        }
    }
    Ok(tasks)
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
        PrewarmProgramTask::OutputHeadFunction(spec) => {
            let compiled_program = load_lazy_output_head_function_spec(spec)?;
            drop(compiled_program);
        }
        PrewarmProgramTask::DecoderBucket(spec) => {
            let compiled_program = load_lazy_chunk_bucket_spec(spec)?;
            drop(compiled_program);
        }
        PrewarmProgramTask::Drafter {
            drafter_path,
            drafter_shape,
        } => {
            let drafter_runner = DFlashDrafterRunner::load(
                drafter_path,
                drafter_shape.clone(),
                CoreMlComputeUnits::CpuAndNeuralEngine,
            )?;
            drop(drafter_runner);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "prewarm_tests.rs"]
pub(crate) mod tests;
