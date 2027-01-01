//! Runtime admission, `astro_neural_engine_program_cache` compilation, warm
//! load, and between-request telemetry settlement for Qwen4 `Mixer OUT`
//! Thermal Offload Mode (issue #3661).

use std::path::{Path, PathBuf};
use std::time::Instant;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::{ModelLoadStage, NeuralEnginePrefillStatus, WorkerChunkingConfiguration};
use memory_policy::neural_engine_admission::{
    NeuralEnginePrefillAdmission, NeuralEnginePrefillMemoryRequirements,
};
use neural_engine::documents::mixer_out::MixerOutShape;
use neural_engine_runtime::host_description::{apple_silicon_generation, current_host_environment};

use super::ane_sidecar_program_cache::{
    compile_sidecar_package_atomically, load_compiled_sidecar_with_retry,
    prune_superseded_sidecar_cache_entries, sanitize_host_key,
    sidecar_program_cache_entry_directory,
};
use super::neural_engine_mixer_out_offload::NeuralEngineMixerOutOffload;
use crate::qwen3_5_core::artifacts::{
    QwenAneMixerOutSliceManifest, QwenAnePrefillWeightEncoding, ValidatedQwenAnePrefillSidecar,
};
use crate::qwen3_5_core::model::attention::mixer_out_engine::MixerOutEngine;
use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;

const ANE_MIXER_OUT_CACHE_SUBDIRECTORY_PREFIX: &str = "qwen-ane-mixer-out";
const MIXER_OUT_COMPILED_DIRECTORY_NAME: &str = "mixer_out.mlmodelc";
const MIXER_OUT_SLICE_NAME: &str = "mixer_out";
/// Shared 2-slot ping-pong IOSurface pair footprint at `T = 512` (`2 * 6 MiB`).
const SHARED_PING_PONG_SURFACE_BYTES: u64 = 12 * 1_024 * 1_024;
/// Qwen4-35B-A3B `Mixer OUT` share of total text-prefill FLOPs (`11.7%` rounded).
const MIXER_OUT_PREFILL_FLOPS_SHARE_PERCENT: u32 = 12;

/// Priority-ordered selection of the strongest pre-baked ANE prefill engine
/// present in a hybrid checkpoint sidecar (#3684).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HybridPrefillSliceChoice {
    ConcurrentOverlap,
    AttentionInThermalOffload,
    MixerOutThermalOffload,
}

/// Chooses the best packaged ANE prefill slice automatically whenever ANE
/// prefill is enabled (`shared_expert` Concurrent Overlap -> `attn_in` ->
/// `mixer_out`) so checkpoint upgrades never fail with a mode mismatch.
pub(crate) const fn select_best_hybrid_prefill_slice(
    has_shared_expert: bool,
    has_attn_in: bool,
    has_mixer_out: bool,
) -> Option<HybridPrefillSliceChoice> {
    if has_shared_expert {
        return Some(HybridPrefillSliceChoice::ConcurrentOverlap);
    }
    if has_attn_in {
        return Some(HybridPrefillSliceChoice::AttentionInThermalOffload);
    }
    if has_mixer_out {
        return Some(HybridPrefillSliceChoice::MixerOutThermalOffload);
    }
    None
}

/// Attempts to attach the strongest pre-baked ANE prefill engine packaged in
/// `astronomical-ane-prefill.json` onto `model` (`Shared Expert [+ in_proj_z]`
/// Concurrent Overlap, falling back cleanly to `Attention-IN` or `Mixer OUT`
/// on earlier checkpoints, issue #3684).
///
/// Models without `astronomical-ane-prefill.json` always return `None` silently
/// so default-on `"on"` never emits noise on GPU-only checkpoints or blocks
/// dense-model `experimental_neural_engine_prefill_enabled`. Hybrid checkpoints
/// explicitly configured to `"off"` return `Some(NeuralEnginePrefillStatus::Off)`
/// so Observatory still advertises the switch to turn ANE prefill back on.
pub fn attach_qwen_ane_mixer_out_thermal_offload(
    model: &mut Qwen3_5ModelBase,
    model_payload_bytes_in_memory: u64,
    chunking: &WorkerChunkingConfiguration,
    astro_neural_engine_program_cache_directory: Option<&Path>,
    progress_reporter: &LoadProgressReporter,
) -> Option<NeuralEnginePrefillStatus> {
    let sidecar = model.optional_accelerators.ane_prefill_sidecar.clone()?;
    if !chunking.is_neural_engine_prefill_enabled() {
        return Some(NeuralEnginePrefillStatus::Off);
    }
    let slice_choice = select_best_hybrid_prefill_slice(
        sidecar.manifest.shared_expert.is_some(),
        sidecar.manifest.attn_in.is_some(),
        sidecar.manifest.mixer_out.is_some(),
    )?;
    let attach_result = match slice_choice {
        HybridPrefillSliceChoice::ConcurrentOverlap => {
            super::neural_engine_dual_prefill_lifecycle::attach_concurrent_overlap_mode(
                model,
                model_payload_bytes_in_memory,
                &sidecar,
                astro_neural_engine_program_cache_directory,
                progress_reporter,
            )
        }
        HybridPrefillSliceChoice::AttentionInThermalOffload => {
            let attn_in = sidecar.manifest.attn_in.as_ref()?;
            super::neural_engine_dual_prefill_lifecycle::attach_attention_in_thermal_offload(
                model,
                model_payload_bytes_in_memory,
                &sidecar,
                attn_in,
                astro_neural_engine_program_cache_directory,
                progress_reporter,
            )
        }
        HybridPrefillSliceChoice::MixerOutThermalOffload => {
            let slice = sidecar.manifest.mixer_out.clone()?;
            attach_mixer_out_slice(
                model,
                model_payload_bytes_in_memory,
                &sidecar,
                &slice,
                astro_neural_engine_program_cache_directory,
                progress_reporter,
            )
        }
    };
    Some(attach_result.unwrap_or_else(|reason| unavailable_status(&reason)))
}

fn attach_mixer_out_slice(
    model: &mut Qwen3_5ModelBase,
    model_payload_bytes_in_memory: u64,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneMixerOutSliceManifest,
    astro_neural_engine_program_cache_directory: Option<&Path>,
    progress_reporter: &LoadProgressReporter,
) -> Result<NeuralEnginePrefillStatus, String> {
    validate_chip_and_memory_admission(model, model_payload_bytes_in_memory, sidecar, slice)?;
    open_and_attach_mixer_out_engine(
        model,
        sidecar,
        slice,
        astro_neural_engine_program_cache_directory,
        progress_reporter,
    )
}

fn open_and_attach_mixer_out_engine(
    model: &mut Qwen3_5ModelBase,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneMixerOutSliceManifest,
    astro_neural_engine_program_cache_directory: Option<&Path>,
    progress_reporter: &LoadProgressReporter,
) -> Result<NeuralEnginePrefillStatus, String> {
    let started = Instant::now();
    let total_layers = sidecar.manifest.layer_count;
    report_ane_prefill_compile_progress(progress_reporter, started, 0, total_layers);
    let slice_digest = sidecar.slice_cache_digest(MIXER_OUT_SLICE_NAME, &slice.package_file, slice);
    let resolved = resolve_or_compile_sidecar_package(
        sidecar,
        ANE_MIXER_OUT_CACHE_SUBDIRECTORY_PREFIX,
        &slice_digest,
        &slice.package_file,
        slice.compiled_package_file.as_deref(),
        MIXER_OUT_COMPILED_DIRECTORY_NAME,
        astro_neural_engine_program_cache_directory,
    )?;
    let shape = MixerOutShape::new(
        slice.input_channels,
        slice.output_channels,
        slice.tile_token_count,
    );
    let is_pre_scaled_w8a8 = slice.weight_encoding == QwenAnePrefillWeightEncoding::PreScaledW8A8;
    let offload = load_compiled_sidecar_with_retry(
        &resolved.compiled_path,
        resolved.portable_package.as_deref(),
        resolved.was_cached_before_load,
        |compiled_path| {
            let offload = NeuralEngineMixerOutOffload::open_compiled(
                &model.runtime,
                compiled_path.to_path_buf(),
                shape,
                sidecar.manifest.layer_count,
                is_pre_scaled_w8a8,
                false,
            )
            .map_err(|error| {
                tracing::warn!(error = %error, "failed to open ANE Mixer OUT package");
                "could not open the compiled Apple Neural Engine Mixer OUT package".to_owned()
            })?
            .with_vision_in_flight_counter(std::sync::Arc::clone(
                &model.optional_accelerators.vision_in_flight_count,
            ));
            offload
                .load_all_layers_with_progress(|completed, total| {
                    report_ane_prefill_compile_progress(
                        progress_reporter,
                        started,
                        completed,
                        total,
                    );
                })
                .map_err(|error| {
                    tracing::warn!(error = %error, "failed to warm-load ANE Mixer OUT layers");
                    "could not warm-load Apple Neural Engine Mixer OUT layer functions".to_owned()
                })?;
            Ok::<_, String>(offload)
        },
    )?
    .with_ephemeral_compile_directory(resolved.ephemeral_directory);
    let telemetry = offload.telemetry_snapshot();
    tracing::info!(
        layers = sidecar.manifest.layer_count,
        tile_tokens = slice.tile_token_count,
        encoding = slice.weight_encoding.wire_label(),
        warm_load_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        "attached Apple Neural Engine Mixer OUT Thermal Offload"
    );
    model.optional_accelerators.mixer_out_engine = Some(Box::new(offload));
    Ok(NeuralEnginePrefillStatus::ThermalOffload {
        slice_name: MIXER_OUT_SLICE_NAME.to_owned(),
        layer_count: u32::try_from(sidecar.manifest.layer_count).unwrap_or(u32::MAX),
        loaded_layer_count: u32::try_from(telemetry.loaded_layer_count).unwrap_or(u32::MAX),
        tile_token_count: u32::try_from(slice.tile_token_count).unwrap_or(u32::MAX),
        weight_encoding: slice.weight_encoding.wire_label().to_owned(),
        prefill_flops_share_percent: MIXER_OUT_PREFILL_FLOPS_SHARE_PERCENT,
        weight_payload_bytes: sidecar.sidecar_payload_bytes,
        offloaded_tokens_count: telemetry.offloaded_tokens,
        total_ane_predict_ms: telemetry.total_ane_predict_microseconds / 1_000,
    })
}

/// Settles live `Mixer OUT` Thermal Offload counters or failure recovery between
/// requests so `/v1/status`, macOS menu bar, and Observatory stay up to date.
pub fn settle_mixer_out_thermal_offload(
    model: &mut Qwen3_5ModelBase,
    current_status: &NeuralEnginePrefillStatus,
) -> Option<NeuralEnginePrefillStatus> {
    if let Some(updated) = super::neural_engine_dual_prefill_lifecycle::settle_dual_prefill_engines(
        model,
        current_status,
    ) {
        return Some(updated);
    }
    let engine = model.optional_accelerators.mixer_out_engine.as_ref()?;
    if engine.has_failed() {
        tracing::warn!("releasing ANE Mixer OUT Thermal Offload after runtime failure");
        model.optional_accelerators.mixer_out_engine = None;
        return Some(unavailable_status(
            "Apple Neural Engine Mixer OUT failed, so prefill stays on the GPU until reload",
        ));
    }
    sync_mixer_out_engine_counters(engine.as_ref(), current_status)
}

/// Read-only live counter poll for hybrid ANE prefill (`ConcurrentOverlap` or
/// `ThermalOffload`) during active prompt processing (#3794).
pub fn poll_live_hybrid_prefill_counters(
    model: &Qwen3_5ModelBase,
    current_status: &NeuralEnginePrefillStatus,
) -> Option<NeuralEnginePrefillStatus> {
    if let Some(updated) = super::neural_engine_dual_prefill_lifecycle::poll_dual_prefill_counters(
        model,
        current_status,
    ) {
        return Some(updated);
    }
    let engine = model
        .optional_accelerators
        .mixer_out_engine
        .as_ref()
        .filter(|e| !e.has_failed())?;
    sync_mixer_out_engine_counters(engine.as_ref(), current_status)
}

fn sync_mixer_out_engine_counters(
    engine: &dyn MixerOutEngine,
    current_status: &NeuralEnginePrefillStatus,
) -> Option<NeuralEnginePrefillStatus> {
    let telemetry = engine.telemetry_snapshot();
    let new_loaded = u32::try_from(telemetry.loaded_layer_count).unwrap_or(u32::MAX);
    let new_tokens = telemetry.offloaded_tokens;
    let new_predict_ms = telemetry.total_ane_predict_microseconds / 1_000;
    update_hybrid_prefill_status_counters(current_status, new_loaded, new_tokens, new_predict_ms)
}

pub(crate) fn update_hybrid_prefill_status_counters(
    current_status: &NeuralEnginePrefillStatus,
    new_loaded: u32,
    new_tokens: u64,
    new_predict_ms: u64,
) -> Option<NeuralEnginePrefillStatus> {
    let mut updated = current_status.clone();
    match &mut updated {
        NeuralEnginePrefillStatus::ThermalOffload {
            loaded_layer_count,
            offloaded_tokens_count,
            total_ane_predict_ms,
            ..
        }
        | NeuralEnginePrefillStatus::ConcurrentOverlap {
            loaded_layer_count,
            offloaded_tokens_count,
            total_ane_predict_ms,
            ..
        } => {
            if *loaded_layer_count == new_loaded
                && *offloaded_tokens_count == new_tokens
                && *total_ane_predict_ms == new_predict_ms
            {
                return None;
            }
            *loaded_layer_count = new_loaded;
            *offloaded_tokens_count = new_tokens;
            *total_ane_predict_ms = new_predict_ms;
            Some(updated)
        }
        _ => None,
    }
}

fn validate_chip_and_memory_admission(
    model: &Qwen3_5ModelBase,
    model_payload_bytes_in_memory: u64,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneMixerOutSliceManifest,
) -> Result<(), String> {
    check_apple_silicon_generation_gate(
        apple_silicon_generation(),
        slice.minimum_apple_silicon_generation,
    )?;
    let ceiling_bytes = model.mlx_active_memory_ceiling_bytes();
    let program_bytes = sidecar
        .sidecar_payload_bytes
        .saturating_add(SHARED_PING_PONG_SURFACE_BYTES);
    check_thermal_offload_memory_admission(
        model_payload_bytes_in_memory,
        program_bytes,
        ceiling_bytes,
    )
}

pub(crate) fn check_apple_silicon_generation_gate(
    detected_generation: Option<u32>,
    required_generation: u32,
) -> Result<(), String> {
    match detected_generation {
        Some(generation) if generation >= required_generation => Ok(()),
        Some(generation) => Err(format!(
            "Apple M{generation} does not support native W8A8 Neural Engine streaming (requires M{required_generation} or newer)"
        )),
        None => Err("Apple Neural Engine Thermal Offload requires Apple Silicon macOS".to_owned()),
    }
}

pub(crate) fn check_thermal_offload_memory_admission(
    resident_model_payload_bytes: u64,
    program_bytes: u64,
    active_memory_ceiling_bytes: u64,
) -> Result<(), String> {
    // Allow streaming models whose active resident core weights + ANE programs
    // fit under the ceiling; refuse when even resident weights + ANE programs
    // would exceed the configured limit.
    let decision = NeuralEnginePrefillMemoryRequirements {
        resident_model_payload_bytes,
        one_chunk_state_bytes: 0,
        program_bytes,
        active_memory_ceiling_bytes,
    }
    .decide();
    match decision {
        NeuralEnginePrefillAdmission::Admitted => Ok(()),
        NeuralEnginePrefillAdmission::Refused { .. } => Err(
            "insufficient memory headroom under the active memory limit for Apple Neural Engine Mixer OUT programs".to_owned(),
        ),
    }
}

/// Emits discrete layer compilation/loading progress into `LoadProgressReporter`.
/// `load_announcement` withholds the `CompilingNeuralEngine` label for fast warm
/// reloads (< 3 s) while promoting genuine cold compilations into live progress
/// bars and extending the daemon's load stall window (#3682).
pub(crate) fn report_ane_prefill_compile_progress(
    progress_reporter: &LoadProgressReporter,
    started_at: Instant,
    completed_layers: usize,
    total_layers: usize,
) {
    let completed = u32::try_from(completed_layers).unwrap_or(u32::MAX);
    let total = u32::try_from(total_layers).unwrap_or(u32::MAX);
    let elapsed_millis = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    progress_reporter.report_stage(
        completed,
        total,
        elapsed_millis,
        ModelLoadStage::CompilingNeuralEngine,
    );
}

pub(crate) struct ResolvedSidecarPackage {
    pub(crate) compiled_path: PathBuf,
    pub(crate) ephemeral_directory: Option<PathBuf>,
    pub(crate) portable_package: Option<PathBuf>,
    pub(crate) was_cached_before_load: bool,
}

pub(crate) fn resolve_or_compile_sidecar_package(
    sidecar: &ValidatedQwenAnePrefillSidecar,
    cache_prefix: &str,
    slice_cache_digest: &str,
    package_file: &str,
    compiled_package_file: Option<&str>,
    compiled_dir_name: &str,
    astro_neural_engine_program_cache_directory: Option<&Path>,
) -> Result<ResolvedSidecarPackage, String> {
    if let Some(bundled) = sidecar.bundled_compiled_slice_path(compiled_package_file) {
        return Ok(ResolvedSidecarPackage {
            compiled_path: bundled,
            ephemeral_directory: None,
            portable_package: None,
            was_cached_before_load: false,
        });
    }
    let portable_package = sidecar.portable_slice_package_path(package_file);
    let (target_dir, ephemeral_dir) = match astro_neural_engine_program_cache_directory {
        Some(cache_root) => (
            sidecar_program_cache_entry_directory(cache_root, cache_prefix, slice_cache_digest),
            None,
        ),
        None => {
            let short_digest = slice_cache_digest.get(..16).unwrap_or(slice_cache_digest);
            let host_suffix =
                sanitize_host_key(current_host_environment().unwrap_or("unknown-host"));
            let ephemeral = std::env::temp_dir().join(format!(
                "{cache_prefix}-{short_digest}-{host_suffix}-pid-{}",
                std::process::id()
            ));
            (ephemeral.clone(), Some(ephemeral))
        }
    };
    let compiled_path = target_dir.join(compiled_dir_name);
    let was_cached_before_load = compiled_path.is_dir();
    if !was_cached_before_load {
        compile_sidecar_package_atomically(&portable_package, &compiled_path).map_err(|error| {
            tracing::warn!(error = %error, package = package_file, "Core ML slice compile failed");
            "Core ML could not compile the Apple Neural Engine prefill slice".to_owned()
        })?;
        if ephemeral_dir.is_none() {
            let _ = prune_superseded_sidecar_cache_entries(
                &target_dir,
                cache_prefix,
                slice_cache_digest,
            );
        }
    }
    Ok(ResolvedSidecarPackage {
        compiled_path,
        ephemeral_directory: ephemeral_dir,
        portable_package: Some(portable_package),
        was_cached_before_load,
    })
}

fn unavailable_status(reason: &str) -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::Unavailable {
        reason: reason.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::neural_engine_mixer_out_offload::offloaded_prompt_tokens_from_layer_tokens;
    use super::{check_apple_silicon_generation_gate, check_thermal_offload_memory_admission};

    #[test]
    fn should_enforce_m2_plus_generation_gate_for_w8a8_and_allow_m1_for_fp16() {
        assert!(check_apple_silicon_generation_gate(Some(5), 2).is_ok());
        assert!(check_apple_silicon_generation_gate(Some(2), 2).is_ok());
        assert!(check_apple_silicon_generation_gate(Some(1), 1).is_ok());
        assert!(check_apple_silicon_generation_gate(Some(1), 2).is_err());
        assert!(check_apple_silicon_generation_gate(None, 2).is_err());
    }

    #[test]
    fn should_enforce_memory_ceiling_admission_for_mixer_out_programs() {
        let gib = 1_073_741_824_u64;
        assert!(check_thermal_offload_memory_admission(22 * gib, gib / 2, 36 * gib).is_ok());
        assert!(check_thermal_offload_memory_admission(36 * gib, gib / 2, 36 * gib).is_err());
    }

    #[test]
    fn should_convert_layer_token_invocations_into_prompt_tokens_accurately() {
        // 40 layers * 9 full 512-token tiles = 184,320 layer-tokens -> 4,608 prompt tokens.
        assert_eq!(
            offloaded_prompt_tokens_from_layer_tokens(184_320, 40),
            4_608
        );
        assert_eq!(offloaded_prompt_tokens_from_layer_tokens(0, 40), 0);
        assert_eq!(offloaded_prompt_tokens_from_layer_tokens(512, 0), 512);
    }

    #[test]
    fn should_prefer_concurrent_overlap_and_fall_back_gracefully_across_slice_generations() {
        use super::{HybridPrefillSliceChoice, select_best_hybrid_prefill_slice};

        assert_eq!(
            select_best_hybrid_prefill_slice(true, true, true),
            Some(HybridPrefillSliceChoice::ConcurrentOverlap)
        );
        assert_eq!(
            select_best_hybrid_prefill_slice(true, false, false),
            Some(HybridPrefillSliceChoice::ConcurrentOverlap)
        );
        assert_eq!(
            select_best_hybrid_prefill_slice(false, true, true),
            Some(HybridPrefillSliceChoice::AttentionInThermalOffload)
        );
        assert_eq!(
            select_best_hybrid_prefill_slice(false, false, true),
            Some(HybridPrefillSliceChoice::MixerOutThermalOffload)
        );
        assert_eq!(select_best_hybrid_prefill_slice(false, false, false), None);
    }

    #[test]
    fn should_emit_compiling_neural_engine_stage_progress_for_prefill_slices() {
        use engine_core::inference_engine::{LoadProgressKind, LoadProgressReporter};
        use ipc_protocol::ModelLoadStage;
        use std::time::Instant;

        let (reporter, mut receiver) = LoadProgressReporter::channel();
        let started_at = Instant::now();
        super::report_ane_prefill_compile_progress(&reporter, started_at, 0, 80);
        super::report_ane_prefill_compile_progress(&reporter, started_at, 40, 80);
        super::report_ane_prefill_compile_progress(&reporter, started_at, 80, 80);

        let mut observed = Vec::new();
        while let Ok(update) = receiver.try_recv() {
            observed.push((update.kind, update.completed_units, update.total_units));
        }
        assert_eq!(
            observed,
            vec![
                (
                    LoadProgressKind::ModelLoad {
                        stage: Some(ModelLoadStage::CompilingNeuralEngine)
                    },
                    0,
                    80
                ),
                (
                    LoadProgressKind::ModelLoad {
                        stage: Some(ModelLoadStage::CompilingNeuralEngine)
                    },
                    40,
                    80
                ),
                (
                    LoadProgressKind::ModelLoad {
                        stage: Some(ModelLoadStage::CompilingNeuralEngine)
                    },
                    80,
                    80
                ),
            ]
        );
    }
}
