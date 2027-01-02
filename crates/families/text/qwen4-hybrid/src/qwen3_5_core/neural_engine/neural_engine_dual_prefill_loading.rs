//! Concurrent dual-package Core ML compilation and bounded-parallel
//! multifunction warm-loading helpers for Qwen4 ANE prefill sidecars (#3691).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use engine_core::inference_engine::LoadProgressReporter;
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::async_tile_runner::AneExecutionTicketQueue;
use neural_engine::decoder_run::attention_in_runner::AttentionInRunner;
use neural_engine::decoder_run::mixer_out_runner::MixerOutRunner;
use neural_engine::decoder_run::parallel_layer_loading::DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY;
use neural_engine::documents::mixer_out::MixerOutShape;

use super::ane_sidecar_program_cache::load_compiled_sidecar_with_retry;
use super::neural_engine_attention_in_offload::{
    NeuralEngineAttentionInOffload, NeuralEngineAttentionInOverlap, NeuralEngineAttnGateOverlap,
};
use super::neural_engine_mixer_out_lifecycle::{
    report_ane_prefill_compile_progress, resolve_or_compile_sidecar_package,
};
use super::neural_engine_shared_expert_overlap::NeuralEngineSharedExpertOverlap;
use crate::qwen3_5_core::artifacts::{
    QwenAneAttentionInSliceManifest, QwenAneAttnGateSliceManifest, QwenAnePrefillWeightEncoding,
    QwenAneSharedExpertSliceManifest, ValidatedQwenAnePrefillSidecar,
};
use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;

const ANE_DUAL_PREFILL_CACHE_PREFIX: &str = "qwen-ane-dual-prefill";

/// Tracks cumulative per-layer compilation/warm-load progress across one or two
/// prefill slices attached during model load (#3682, #3691).
pub(super) struct SliceLoadProgress<'a> {
    reporter: &'a LoadProgressReporter,
    started_at: Instant,
    completed_slots: Mutex<usize>,
    total_slots: usize,
}

impl<'a> SliceLoadProgress<'a> {
    pub(super) fn start(reporter: &'a LoadProgressReporter, total_slots: usize) -> Self {
        let progress = Self {
            reporter,
            started_at: Instant::now(),
            completed_slots: Mutex::new(0),
            total_slots,
        };
        report_ane_prefill_compile_progress(progress.reporter, progress.started_at, 0, total_slots);
        progress
    }

    pub(super) fn advance_one_slot(&self) {
        if let Ok(mut completed) = self.completed_slots.lock() {
            *completed = completed.saturating_add(1).min(self.total_slots);
            report_ane_prefill_compile_progress(
                self.reporter,
                self.started_at,
                *completed,
                self.total_slots,
            );
        }
    }

    pub(super) fn elapsed_millis(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

pub(super) struct CompiledSlicePackage {
    pub(super) compiled_path: PathBuf,
    pub(super) ephemeral_directory: Option<PathBuf>,
    pub(super) portable_package: Option<PathBuf>,
    pub(super) was_cached_before_load: bool,
}

impl CompiledSlicePackage {
    fn cleanup_ephemeral(self) {
        if let Some(directory) = self.ephemeral_directory {
            let _ = std::fs::remove_dir_all(directory);
        }
    }
}

struct WarmedSliceRunner<Runner> {
    runner: Runner,
    ephemeral_directory: Option<PathBuf>,
}

pub(super) fn load_concurrent_overlap_engines(
    model: &Qwen3_5ModelBase,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    shared_expert: &QwenAneSharedExpertSliceManifest,
    usable_attn_gate: Option<&QwenAneAttnGateSliceManifest>,
    cache_directory: Option<&Path>,
    load_progress: &SliceLoadProgress<'_>,
) -> Result<
    (
        NeuralEngineSharedExpertOverlap,
        Option<NeuralEngineAttnGateOverlap>,
    ),
    String,
> {
    let resolve_se = || resolve_shared_expert_slice(sidecar, shared_expert, cache_directory);
    let warm_se = |path: PathBuf| {
        warm_shared_expert_runner(
            path,
            shared_expert,
            sidecar.manifest.layer_count,
            load_progress,
        )
    };

    let vision_counter = std::sync::Arc::clone(&model.optional_accelerators.vision_in_flight_count);
    let Some(attn_gate) = usable_attn_gate else {
        let warmed_se = warm_single_slice_or_cleanup(resolve_se()?, warm_se)?;
        let se_engine =
            NeuralEngineSharedExpertOverlap::from_runner(&model.runtime, warmed_se.runner, false)?
                .with_ephemeral_compile_directory(warmed_se.ephemeral_directory)
                .with_vision_in_flight_counter(vision_counter);
        return Ok((se_engine, None));
    };

    let gate_shape = MixerOutShape::new(
        attn_gate.input_channels,
        attn_gate.output_channels,
        attn_gate.tile_token_count,
    );
    let (warmed_se, warmed_gate) = compile_and_warm_slice_pair(
        resolve_se,
        || resolve_attn_gate_slice(sidecar, attn_gate, cache_directory),
        warm_se,
        |path| {
            open_and_warm_mixer_out_runner(
                path,
                gate_shape,
                attn_gate.layer_indices.len(),
                "output-gate",
                load_progress,
            )
        },
        "ANE Shared Expert compile thread panicked",
    )?;
    let se_engine =
        NeuralEngineSharedExpertOverlap::from_runner(&model.runtime, warmed_se.runner, false)?
            .with_ephemeral_compile_directory(warmed_se.ephemeral_directory)
            .with_vision_in_flight_counter(vision_counter);
    let gate_engine =
        build_attn_gate_engine(model, sidecar.manifest.layer_count, attn_gate, warmed_gate)?;
    Ok((se_engine, Some(gate_engine)))
}

fn build_attn_gate_engine(
    model: &Qwen3_5ModelBase,
    decoder_layer_count: usize,
    attn_gate: &QwenAneAttnGateSliceManifest,
    warmed_gate: WarmedSliceRunner<MixerOutRunner>,
) -> Result<NeuralEngineAttnGateOverlap, String> {
    let mut gdn_slot_by_decoder_layer = vec![None; decoder_layer_count];
    for (slot, &layer_index) in attn_gate.layer_indices.iter().enumerate() {
        gdn_slot_by_decoder_layer[layer_index] = Some(slot);
    }
    let is_pre_scaled_w8a8 =
        attn_gate.weight_encoding == QwenAnePrefillWeightEncoding::PreScaledW8A8;
    Ok(NeuralEngineAttnGateOverlap::from_runner(
        &model.runtime,
        warmed_gate.runner,
        gdn_slot_by_decoder_layer,
        is_pre_scaled_w8a8,
        false,
    )?
    .with_ephemeral_compile_directory(warmed_gate.ephemeral_directory)
    .with_vision_in_flight_counter(std::sync::Arc::clone(
        &model.optional_accelerators.vision_in_flight_count,
    )))
}

fn resolve_shared_expert_slice(
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneSharedExpertSliceManifest,
    cache_directory: Option<&Path>,
) -> Result<CompiledSlicePackage, String> {
    let digest = sidecar.slice_cache_digest("shared_expert", &slice.package_file, slice);
    resolve_slice_package(
        sidecar,
        &digest,
        &slice.package_file,
        slice.compiled_package_file.as_deref(),
        "shared_expert.mlmodelc",
        cache_directory,
    )
}

fn resolve_attn_gate_slice(
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneAttnGateSliceManifest,
    cache_directory: Option<&Path>,
) -> Result<CompiledSlicePackage, String> {
    let digest = sidecar.slice_cache_digest("in_proj_z", &slice.package_file, slice);
    resolve_slice_package(
        sidecar,
        &digest,
        &slice.package_file,
        slice.compiled_package_file.as_deref(),
        "in_proj_z.mlmodelc",
        cache_directory,
    )
}

/// Compiles and warm-loads `shared_expert.mlpackage` (`40` FP16 slots) and
/// `attn_in.mlpackage` (`40` `PreScaledW8A8` slots) concurrently, binding both
/// asynchronous runners to one shared [`AneExecutionTicketQueue`] so
/// `Shared Expert` and Cross-Span Lookahead `Attention-IN` execute in strict
/// FIFO order without ANE tile interleaving.
pub(super) fn load_pipelined_shared_expert_and_attention_in(
    model: &Qwen3_5ModelBase,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    shared_expert: &QwenAneSharedExpertSliceManifest,
    attn_in: &QwenAneAttentionInSliceManifest,
    cache_directory: Option<&Path>,
    load_progress: &SliceLoadProgress<'_>,
) -> Result<
    (
        NeuralEngineSharedExpertOverlap,
        NeuralEngineAttentionInOverlap,
    ),
    String,
> {
    let is_pre_scaled_w8a8 = attn_in.weight_encoding == QwenAnePrefillWeightEncoding::PreScaledW8A8;
    let (warmed_se, warmed_attn) = compile_and_warm_slice_pair(
        || resolve_shared_expert_slice(sidecar, shared_expert, cache_directory),
        || resolve_attn_in_slice(sidecar, attn_in, cache_directory),
        |path| {
            warm_shared_expert_runner(
                path,
                shared_expert,
                sidecar.manifest.layer_count,
                load_progress,
            )
        },
        |path| open_and_warm_attn_in_runner(path, attn_in, load_progress),
        "ANE Shared Expert compile thread panicked",
    )?;
    let ticket_queue = AneExecutionTicketQueue::new();
    let vision_counter = std::sync::Arc::clone(&model.optional_accelerators.vision_in_flight_count);
    let se_engine = NeuralEngineSharedExpertOverlap::from_runner_with_ticket_queue(
        &model.runtime,
        warmed_se.runner,
        false,
        Some(std::sync::Arc::clone(&ticket_queue)),
    )?
    .with_ephemeral_compile_directory(warmed_se.ephemeral_directory)
    .with_vision_in_flight_counter(std::sync::Arc::clone(&vision_counter));
    let attn_engine = NeuralEngineAttentionInOverlap::from_runner_with_ticket_queue(
        &model.runtime,
        warmed_attn.runner,
        is_pre_scaled_w8a8,
        false,
        Some(ticket_queue),
    )?
    .with_ephemeral_compile_directory(warmed_attn.ephemeral_directory)
    .with_vision_in_flight_counter(vision_counter);
    Ok((se_engine, attn_engine))
}

pub(super) fn load_attention_in_and_optional_shared_expert(
    model: &Qwen3_5ModelBase,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    attn_in: &QwenAneAttentionInSliceManifest,
    pair_shared_expert: Option<&QwenAneSharedExpertSliceManifest>,
    cache_directory: Option<&Path>,
    load_progress: &SliceLoadProgress<'_>,
) -> Result<
    (
        NeuralEngineAttentionInOffload,
        Option<NeuralEngineSharedExpertOverlap>,
    ),
    String,
> {
    let is_pre_scaled_w8a8 = attn_in.weight_encoding == QwenAnePrefillWeightEncoding::PreScaledW8A8;
    let resolve_attn = || resolve_attn_in_slice(sidecar, attn_in, cache_directory);
    let warm_attn = |path: PathBuf| open_and_warm_attn_in_runner(path, attn_in, load_progress);

    let vision_counter = std::sync::Arc::clone(&model.optional_accelerators.vision_in_flight_count);
    let Some(shared_expert) = pair_shared_expert else {
        let warmed_attn = warm_single_slice_or_cleanup(resolve_attn()?, warm_attn)?;
        let attn_engine = NeuralEngineAttentionInOffload::from_runner(
            &model.runtime,
            warmed_attn.runner,
            is_pre_scaled_w8a8,
            false,
        )
        .with_ephemeral_compile_directory(warmed_attn.ephemeral_directory)
        .with_vision_in_flight_counter(vision_counter);
        return Ok((attn_engine, None));
    };

    let (warmed_attn, warmed_se) = compile_and_warm_slice_pair(
        resolve_attn,
        || resolve_shared_expert_slice(sidecar, shared_expert, cache_directory),
        warm_attn,
        |path| {
            warm_shared_expert_runner(
                path,
                shared_expert,
                sidecar.manifest.layer_count,
                load_progress,
            )
        },
        "ANE Attention-IN compile thread panicked",
    )?;
    let attn_engine = NeuralEngineAttentionInOffload::from_runner(
        &model.runtime,
        warmed_attn.runner,
        is_pre_scaled_w8a8,
        false,
    )
    .with_ephemeral_compile_directory(warmed_attn.ephemeral_directory)
    .with_vision_in_flight_counter(std::sync::Arc::clone(&vision_counter));
    let se_engine =
        NeuralEngineSharedExpertOverlap::from_runner(&model.runtime, warmed_se.runner, false)?
            .with_ephemeral_compile_directory(warmed_se.ephemeral_directory)
            .with_vision_in_flight_counter(vision_counter);
    Ok((attn_engine, Some(se_engine)))
}

fn resolve_attn_in_slice(
    sidecar: &ValidatedQwenAnePrefillSidecar,
    attn_in: &QwenAneAttentionInSliceManifest,
    cache_directory: Option<&Path>,
) -> Result<CompiledSlicePackage, String> {
    let slice_digest = sidecar.slice_cache_digest("attn_in", &attn_in.package_file, attn_in);
    resolve_slice_package(
        sidecar,
        &slice_digest,
        &attn_in.package_file,
        attn_in.compiled_package_file.as_deref(),
        "attn_in.mlmodelc",
        cache_directory,
    )
}

fn warm_shared_expert_runner(
    compiled_path: PathBuf,
    shared_expert: &QwenAneSharedExpertSliceManifest,
    layer_count: usize,
    load_progress: &SliceLoadProgress<'_>,
) -> Result<MixerOutRunner, String> {
    let se_shape = MixerOutShape::new(
        shared_expert.hidden_channels,
        shared_expert.hidden_channels,
        shared_expert.tile_token_count,
    );
    open_and_warm_mixer_out_runner(
        compiled_path,
        se_shape,
        layer_count,
        "Shared Expert",
        load_progress,
    )
}

fn resolve_slice_package(
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice_digest: &str,
    package_file: &str,
    compiled_package_file: Option<&str>,
    compiled_dir_name: &str,
    cache_directory: Option<&Path>,
) -> Result<CompiledSlicePackage, String> {
    let resolved = resolve_or_compile_sidecar_package(
        sidecar,
        ANE_DUAL_PREFILL_CACHE_PREFIX,
        slice_digest,
        package_file,
        compiled_package_file,
        compiled_dir_name,
        cache_directory,
    )?;
    Ok(CompiledSlicePackage {
        compiled_path: resolved.compiled_path,
        ephemeral_directory: resolved.ephemeral_directory,
        portable_package: resolved.portable_package,
        was_cached_before_load: resolved.was_cached_before_load,
    })
}

fn open_and_warm_mixer_out_runner(
    compiled_path: PathBuf,
    shape: MixerOutShape,
    layer_count: usize,
    slice_label: &str,
    load_progress: &SliceLoadProgress<'_>,
) -> Result<MixerOutRunner, String> {
    let mut runner = MixerOutRunner::open_ane(compiled_path, shape, layer_count).map_err(|error| {
        tracing::warn!(error = %error, slice = slice_label, "failed to open ANE prefill package");
        format!("could not open the compiled Apple Neural Engine {slice_label} package")
    })?;
    runner
        .load_all_layers_parallel_with_progress(DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY, |_, _| {
            load_progress.advance_one_slot();
        })
        .map_err(|error| {
            tracing::warn!(error = %error, slice = slice_label, "failed to warm-load ANE prefill layers");
            format!("could not warm-load Apple Neural Engine {slice_label} layers")
        })?;
    Ok(runner)
}

fn open_and_warm_attn_in_runner(
    compiled_path: PathBuf,
    slice: &QwenAneAttentionInSliceManifest,
    load_progress: &SliceLoadProgress<'_>,
) -> Result<AttentionInRunner, String> {
    let mut runner = AttentionInRunner::open(
        compiled_path,
        slice.input_channels,
        slice.tile_token_count,
        slice.layer_output_channels.clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .map_err(|error| {
        tracing::warn!(error = %error, "failed to open ANE Attention-IN package");
        "could not open the compiled Apple Neural Engine Attention-IN package".to_owned()
    })?;
    runner
        .load_all_layers_parallel_with_progress(DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY, |_, _| {
            load_progress.advance_one_slot();
        })
        .map_err(|error| {
            tracing::warn!(error = %error, "failed to warm-load ANE Attention-IN layers");
            "could not warm-load Apple Neural Engine Attention-IN layers".to_owned()
        })?;
    Ok(runner)
}

pub(super) fn unwrap_compiled_pair_or_cleanup_ephemeral(
    first: Result<CompiledSlicePackage, String>,
    second: Result<CompiledSlicePackage, String>,
) -> Result<(CompiledSlicePackage, CompiledSlicePackage), String> {
    match (first, second) {
        (Ok(first_pkg), Ok(second_pkg)) => Ok((first_pkg, second_pkg)),
        (Err(error), second_outcome) => {
            if let Ok(second_pkg) = second_outcome {
                second_pkg.cleanup_ephemeral();
            }
            Err(error)
        }
        (Ok(first_pkg), Err(error)) => {
            first_pkg.cleanup_ephemeral();
            Err(error)
        }
    }
}

/// Compiles two independent `.mlpackage` bundles concurrently on cold boot,
/// then warm-loads each compiled `.mlmodelc` at full 8-thread concurrency so
/// the smaller package never leaves half the threads idle (#3691).
fn compile_and_warm_slice_pair<
    FirstRunner,
    SecondRunner,
    FirstCompileFn,
    SecondCompileFn,
    FirstWarmFn,
    SecondWarmFn,
>(
    first_compile: FirstCompileFn,
    second_compile: SecondCompileFn,
    warm_first: FirstWarmFn,
    warm_second: SecondWarmFn,
    first_panic_message: &str,
) -> Result<
    (
        WarmedSliceRunner<FirstRunner>,
        WarmedSliceRunner<SecondRunner>,
    ),
    String,
>
where
    FirstCompileFn: FnOnce() -> Result<CompiledSlicePackage, String> + Send,
    SecondCompileFn: FnOnce() -> Result<CompiledSlicePackage, String>,
    FirstWarmFn: FnMut(PathBuf) -> Result<FirstRunner, String>,
    SecondWarmFn: FnMut(PathBuf) -> Result<SecondRunner, String>,
{
    let (first_outcome, second_outcome) = std::thread::scope(|scope| {
        let first_handle = scope.spawn(first_compile);
        let second_result = second_compile();
        let first_result = first_handle
            .join()
            .unwrap_or_else(|_| Err(first_panic_message.to_owned()));
        (first_result, second_result)
    });
    let (first_package, second_package) =
        unwrap_compiled_pair_or_cleanup_ephemeral(first_outcome, second_outcome)?;
    let mut warm_first = warm_first;
    let mut warm_second = warm_second;
    let first_warmed = match load_compiled_sidecar_with_retry(
        &first_package.compiled_path,
        first_package.portable_package.as_deref(),
        first_package.was_cached_before_load,
        |path| warm_first(path.to_path_buf()),
    ) {
        Ok(runner) => WarmedSliceRunner {
            runner,
            ephemeral_directory: first_package.ephemeral_directory,
        },
        Err(error) => {
            first_package.cleanup_ephemeral();
            second_package.cleanup_ephemeral();
            return Err(error);
        }
    };
    let second_warmed = match load_compiled_sidecar_with_retry(
        &second_package.compiled_path,
        second_package.portable_package.as_deref(),
        second_package.was_cached_before_load,
        |path| warm_second(path.to_path_buf()),
    ) {
        Ok(runner) => WarmedSliceRunner {
            runner,
            ephemeral_directory: second_package.ephemeral_directory,
        },
        Err(error) => {
            if let Some(directory) = first_warmed.ephemeral_directory {
                let _ = std::fs::remove_dir_all(directory);
            }
            second_package.cleanup_ephemeral();
            return Err(error);
        }
    };
    Ok((first_warmed, second_warmed))
}

fn warm_single_slice_or_cleanup<Runner, WarmFn>(
    package: CompiledSlicePackage,
    mut warm_runner: WarmFn,
) -> Result<WarmedSliceRunner<Runner>, String>
where
    WarmFn: FnMut(PathBuf) -> Result<Runner, String>,
{
    let CompiledSlicePackage {
        compiled_path,
        ephemeral_directory,
        portable_package,
        was_cached_before_load,
    } = package;
    match load_compiled_sidecar_with_retry(
        &compiled_path,
        portable_package.as_deref(),
        was_cached_before_load,
        |path| warm_runner(path.to_path_buf()),
    ) {
        Ok(runner) => Ok(WarmedSliceRunner {
            runner,
            ephemeral_directory,
        }),
        Err(error) => {
            if let Some(directory) = ephemeral_directory {
                let _ = std::fs::remove_dir_all(directory);
            }
            Err(error)
        }
    }
}

#[cfg(test)]
#[path = "neural_engine_dual_prefill_lifecycle_tests.rs"]
mod tests;
