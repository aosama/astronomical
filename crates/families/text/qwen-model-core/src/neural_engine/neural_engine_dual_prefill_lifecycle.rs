//! Dual-engine Apple Neural Engine prefill sidecar admission, compilation, warm
//! loading, and telemetry settlement for Qwen4 `concurrent_overlap` (`Shared
//! Expert` FP16 + GDN `in_proj_z` `PreScaledW8A8`, `70` slots `< 90`, `1.10×`
//! GPU) and upgraded `thermal_offload` (`Attention-IN` + `Shared Expert`, `80`
//! slots `< 90`, `37%` prompt FLOPs at `0.98×` GPU) (issue #3662).

use std::path::Path;
use std::time::Instant;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::NeuralEnginePrefillStatus;
use neural_engine_runtime::host_description::apple_silicon_generation;

use super::neural_engine_attention_in_offload::{
    NeuralEngineAttentionInOffload, NeuralEngineAttnGateOverlap,
};
use super::neural_engine_mixer_out_lifecycle::{
    check_apple_silicon_generation_gate, check_thermal_offload_memory_admission,
    report_ane_prefill_compile_progress, resolve_or_compile_sidecar_package,
    update_hybrid_prefill_status_counters,
};
use super::neural_engine_shared_expert_overlap::NeuralEngineSharedExpertOverlap;
use crate::artifacts::{
    QwenAneAttentionInSliceManifest, QwenAneAttnGateSliceManifest, QwenAnePrefillWeightEncoding,
    QwenAneSharedExpertSliceManifest, ValidatedQwenAnePrefillSidecar,
};
use crate::model::attention::attention_in_engine::AttentionInEngine;
use crate::model::attention::shared_expert_engine::SharedExpertOverlapEngine;
use crate::model::base::Qwen3_5ModelBase;

const ANE_DUAL_PREFILL_CACHE_PREFIX: &str = "qwen-ane-dual-prefill";
/// Process-wide safety ceiling under macOS's `~119` ANE handle limit (issue #3662).
const MAXIMUM_PREFILL_ANE_SLOTS: usize = 89;
/// Shared ping-pong IOSurface pair budget for `Shared Expert` / `in_proj_z` / `Attention-IN`.
const SHARED_EXPERT_SURFACE_BYTES: u64 = 8 * 1_024 * 1_024;
const ATTN_GATE_SURFACE_BYTES: u64 = 12 * 1_024 * 1_024;
const ATTN_IN_SURFACE_BYTES: u64 = 52 * 1_024 * 1_024;

const SHARED_EXPERT_FLOPS_PERCENT: u32 = 4;
const CONCURRENT_OVERLAP_FLOPS_PERCENT: u32 = 14;
const ATTN_IN_FLOPS_PERCENT: u32 = 33;
const ATTN_IN_PLUS_SHARED_EXPERT_FLOPS_PERCENT: u32 = 37;

/// Tracks cumulative per-layer compilation/warm-load progress across one or two
/// prefill slices attached during model load (#3682).
#[derive(Clone, Copy)]
struct SliceLoadProgress<'a> {
    reporter: &'a LoadProgressReporter,
    started_at: Instant,
    completed_offset: usize,
    total_slots: usize,
}

impl<'a> SliceLoadProgress<'a> {
    fn start(reporter: &'a LoadProgressReporter, total_slots: usize) -> Self {
        let progress = Self {
            reporter,
            started_at: Instant::now(),
            completed_offset: 0,
            total_slots,
        };
        progress.report_slice_layer(0);
        progress
    }

    fn report_slice_layer(&self, completed_in_slice: usize) {
        report_ane_prefill_compile_progress(
            self.reporter,
            self.started_at,
            self.completed_offset + completed_in_slice,
            self.total_slots,
        );
    }

    fn with_offset(self, completed_offset: usize) -> Self {
        Self {
            completed_offset,
            ..self
        }
    }

    fn elapsed_millis(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

fn admit_concurrent_overlap_slices<'a>(
    model: &Qwen3_5ModelBase,
    model_payload_bytes_in_memory: u64,
    sidecar: &'a ValidatedQwenAnePrefillSidecar,
) -> Result<
    (
        &'a QwenAneSharedExpertSliceManifest,
        Option<&'a QwenAneAttnGateSliceManifest>,
        usize,
    ),
    String,
> {
    let Some(shared_expert) = sidecar.manifest.shared_expert.as_ref() else {
        return Err(
            "this hybrid model does not include Concurrent Overlap slices (switch to Thermal offload or repackage)"
                .to_owned(),
        );
    };
    let detected_gen = apple_silicon_generation();
    check_apple_silicon_generation_gate(
        detected_gen,
        shared_expert.minimum_apple_silicon_generation,
    )?;
    // On Apple M1, W8A8 `in_proj_z` is skipped automatically so FP16 Shared
    // Expert still delivers a universal 1.05x speedup in 40 ANE slots.
    let usable_attn_gate = sidecar.manifest.attn_gate.as_ref().filter(|gate| {
        check_apple_silicon_generation_gate(detected_gen, gate.minimum_apple_silicon_generation)
            .is_ok()
    });
    let total_slots = sidecar
        .manifest
        .layer_count
        .saturating_add(usable_attn_gate.map_or(0, |gate| gate.layer_indices.len()));
    if total_slots > MAXIMUM_PREFILL_ANE_SLOTS {
        return Err(format!(
            "Concurrent Overlap requires {total_slots} ANE slots, exceeding safe budget ({MAXIMUM_PREFILL_ANE_SLOTS})"
        ));
    }
    let surface_bytes =
        SHARED_EXPERT_SURFACE_BYTES + usable_attn_gate.map_or(0, |_| ATTN_GATE_SURFACE_BYTES);
    check_thermal_offload_memory_admission(
        model_payload_bytes_in_memory,
        sidecar.sidecar_payload_bytes.saturating_add(surface_bytes),
        model.mlx_active_memory_ceiling_bytes(),
    )?;
    Ok((shared_expert, usable_attn_gate, total_slots))
}

/// Attaches `concurrent_overlap` (`Shared Expert` FP16 + optional GDN `in_proj_z`
/// `PreScaledW8A8`, `<= 70` ANE slots) onto `model`.
pub(crate) fn attach_concurrent_overlap_mode(
    model: &mut Qwen3_5ModelBase,
    model_payload_bytes_in_memory: u64,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    cache_directory: Option<&Path>,
    progress_reporter: &LoadProgressReporter,
) -> Result<NeuralEnginePrefillStatus, String> {
    let (shared_expert, usable_attn_gate, total_slots) =
        admit_concurrent_overlap_slices(model, model_payload_bytes_in_memory, sidecar)?;
    let load_progress = SliceLoadProgress::start(progress_reporter, total_slots);
    let se_engine = open_shared_expert_engine(
        model,
        sidecar,
        shared_expert,
        cache_directory,
        load_progress,
    )?;
    let mut loaded_layers = se_engine.telemetry_snapshot().loaded_layer_count;
    let mut slice_name = "shared_expert".to_owned();
    let mut weight_encoding = shared_expert.weight_encoding.wire_label().to_owned();
    let mut flops_percent = SHARED_EXPERT_FLOPS_PERCENT;
    if let Some(attn_gate) = usable_attn_gate {
        let gate_engine = open_attn_gate_engine(
            model,
            sidecar,
            attn_gate,
            cache_directory,
            load_progress.with_offset(loaded_layers),
        )?;
        loaded_layers =
            loaded_layers.saturating_add(gate_engine.telemetry_snapshot().loaded_layer_count);
        slice_name = "shared_expert+in_proj_z".to_owned();
        weight_encoding = format!(
            "{}+{}",
            shared_expert.weight_encoding.wire_label(),
            attn_gate.weight_encoding.wire_label()
        );
        flops_percent = CONCURRENT_OVERLAP_FLOPS_PERCENT;
        model.optional_accelerators.attention_in_engine = Some(Box::new(gate_engine));
    }
    model.optional_accelerators.shared_expert_overlap_engine = Some(Box::new(se_engine));
    tracing::info!(
        slices = %slice_name,
        loaded_layers,
        tile_tokens = shared_expert.tile_token_count,
        warm_load_ms = load_progress.elapsed_millis(),
        "attached Apple Neural Engine Concurrent Overlap prefill"
    );
    Ok(NeuralEnginePrefillStatus::ConcurrentOverlap {
        slice_name,
        layer_count: u32::try_from(total_slots).unwrap_or(u32::MAX),
        loaded_layer_count: u32::try_from(loaded_layers).unwrap_or(u32::MAX),
        tile_token_count: u32::try_from(shared_expert.tile_token_count).unwrap_or(u32::MAX),
        weight_encoding,
        prefill_flops_share_percent: flops_percent,
        weight_payload_bytes: sidecar.sidecar_payload_bytes,
        offloaded_tokens_count: 0,
        total_ane_predict_ms: 0,
    })
}

/// Attaches Phase 3 deep `thermal_offload` (`Attention-IN` 40L + optional
/// concurrent `Shared Expert` 40L = `80` slots `< 90`, `37%` prompt math at
/// `0.98×` GPU) when `attn_in` is declared in `sidecar`.
pub(crate) fn attach_attention_in_thermal_offload(
    model: &mut Qwen3_5ModelBase,
    model_payload_bytes_in_memory: u64,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    attn_in: &QwenAneAttentionInSliceManifest,
    cache_directory: Option<&Path>,
    progress_reporter: &LoadProgressReporter,
) -> Result<NeuralEnginePrefillStatus, String> {
    let detected_gen = apple_silicon_generation();
    check_apple_silicon_generation_gate(detected_gen, attn_in.minimum_apple_silicon_generation)?;
    let pair_shared_expert = sidecar.manifest.shared_expert.as_ref().filter(|se| {
        sidecar.manifest.layer_count.saturating_mul(2) <= MAXIMUM_PREFILL_ANE_SLOTS
            && check_apple_silicon_generation_gate(
                detected_gen,
                se.minimum_apple_silicon_generation,
            )
            .is_ok()
    });
    let total_slots = if pair_shared_expert.is_some() {
        sidecar.manifest.layer_count.saturating_mul(2)
    } else {
        sidecar.manifest.layer_count
    };
    let surface_bytes =
        ATTN_IN_SURFACE_BYTES + pair_shared_expert.map_or(0, |_| SHARED_EXPERT_SURFACE_BYTES);
    check_thermal_offload_memory_admission(
        model_payload_bytes_in_memory,
        sidecar.sidecar_payload_bytes.saturating_add(surface_bytes),
        model.mlx_active_memory_ceiling_bytes(),
    )?;

    let load_progress = SliceLoadProgress::start(progress_reporter, total_slots);
    let attn_engine = open_attn_in_engine(model, sidecar, attn_in, cache_directory, load_progress)?;
    let mut loaded_layers = attn_engine.telemetry_snapshot().loaded_layer_count;
    let mut slice_name = "attn_in".to_owned();
    let mut weight_encoding = attn_in.weight_encoding.wire_label().to_owned();
    let mut flops_percent = ATTN_IN_FLOPS_PERCENT;
    if let Some(shared_expert) = pair_shared_expert {
        let se_engine = open_shared_expert_engine(
            model,
            sidecar,
            shared_expert,
            cache_directory,
            load_progress.with_offset(loaded_layers),
        )?;
        loaded_layers =
            loaded_layers.saturating_add(se_engine.telemetry_snapshot().loaded_layer_count);
        slice_name = "attn_in+shared_expert".to_owned();
        weight_encoding = format!(
            "{}+{}",
            attn_in.weight_encoding.wire_label(),
            shared_expert.weight_encoding.wire_label()
        );
        flops_percent = ATTN_IN_PLUS_SHARED_EXPERT_FLOPS_PERCENT;
        model.optional_accelerators.shared_expert_overlap_engine = Some(Box::new(se_engine));
    }
    model.optional_accelerators.attention_in_engine = Some(Box::new(attn_engine));
    tracing::info!(
        slices = %slice_name,
        loaded_layers,
        tile_tokens = attn_in.tile_token_count,
        warm_load_ms = load_progress.elapsed_millis(),
        "attached Apple Neural Engine Attention-IN Thermal Offload"
    );
    Ok(NeuralEnginePrefillStatus::ThermalOffload {
        slice_name,
        layer_count: u32::try_from(total_slots).unwrap_or(u32::MAX),
        loaded_layer_count: u32::try_from(loaded_layers).unwrap_or(u32::MAX),
        tile_token_count: u32::try_from(attn_in.tile_token_count).unwrap_or(u32::MAX),
        weight_encoding,
        prefill_flops_share_percent: flops_percent,
        weight_payload_bytes: sidecar.sidecar_payload_bytes,
        offloaded_tokens_count: 0,
        total_ane_predict_ms: 0,
    })
}

/// Settles live counters and runtime failures across all Phase 3 dual-engine
/// ANE handles (`shared_expert_overlap_engine` and `attention_in_engine`).
pub(crate) fn settle_dual_prefill_engines(
    model: &mut Qwen3_5ModelBase,
    current_status: &NeuralEnginePrefillStatus,
) -> Option<NeuralEnginePrefillStatus> {
    let has_se = model
        .optional_accelerators
        .shared_expert_overlap_engine
        .is_some();
    let has_attn = model.optional_accelerators.attention_in_engine.is_some();
    if !has_se && !has_attn {
        return None;
    }
    let failed = model
        .optional_accelerators
        .shared_expert_overlap_engine
        .as_ref()
        .is_some_and(|e| e.has_failed())
        || model
            .optional_accelerators
            .attention_in_engine
            .as_ref()
            .is_some_and(|e| e.has_failed());
    if failed {
        tracing::warn!("releasing ANE dual-engine prefill handles after runtime failure");
        model.optional_accelerators.shared_expert_overlap_engine = None;
        model.optional_accelerators.attention_in_engine = None;
        return Some(NeuralEnginePrefillStatus::Unavailable {
            reason: "Apple Neural Engine prefill failed, so prompts stay on the GPU until reload"
                .to_owned(),
        });
    }
    let se_snap = model
        .optional_accelerators
        .shared_expert_overlap_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let attn_snap = model
        .optional_accelerators
        .attention_in_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let new_loaded = u32::try_from(
        se_snap.map_or(0, |t| t.loaded_layer_count) + attn_snap.map_or(0, |t| t.loaded_layer_count),
    )
    .unwrap_or(u32::MAX);
    // Both engines process the same prompt tokens, so report `max` once rather
    // than double-counting prompt tokens across slices.
    let new_tokens = se_snap
        .map_or(0, |t| t.offloaded_tokens)
        .max(attn_snap.map_or(0, |t| t.offloaded_tokens));
    let new_predict_ms = (se_snap.map_or(0, |t| t.total_ane_predict_microseconds)
        + attn_snap.map_or(0, |t| t.total_ane_predict_microseconds))
        / 1_000;
    update_hybrid_prefill_status_counters(current_status, new_loaded, new_tokens, new_predict_ms)
}

fn resolve_dual_prefill_slice(
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice_digest: &str,
    package_file: &str,
    compiled_package_file: Option<&str>,
    compiled_dir_name: &str,
    cache_directory: Option<&Path>,
) -> Result<(std::path::PathBuf, Option<std::path::PathBuf>), String> {
    resolve_or_compile_sidecar_package(
        sidecar,
        ANE_DUAL_PREFILL_CACHE_PREFIX,
        slice_digest,
        package_file,
        compiled_package_file,
        compiled_dir_name,
        cache_directory,
    )
}

fn open_shared_expert_engine(
    model: &Qwen3_5ModelBase,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneSharedExpertSliceManifest,
    cache_directory: Option<&Path>,
    load_progress: SliceLoadProgress<'_>,
) -> Result<NeuralEngineSharedExpertOverlap, String> {
    let slice_digest = sidecar.slice_cache_digest("shared_expert", &slice.package_file, slice);
    let (compiled_path, ephemeral_dir) = resolve_dual_prefill_slice(
        sidecar,
        &slice_digest,
        &slice.package_file,
        slice.compiled_package_file.as_deref(),
        "shared_expert.mlmodelc",
        cache_directory,
    )?;
    let engine = NeuralEngineSharedExpertOverlap::open_compiled(
        &model.runtime,
        compiled_path,
        slice.hidden_channels,
        slice.tile_token_count,
        sidecar.manifest.layer_count,
        false,
    )
    .map_err(|error| {
        tracing::warn!(error = %error, "failed to open ANE Shared Expert package");
        "could not open the compiled Apple Neural Engine Shared Expert package".to_owned()
    })?
    .with_ephemeral_compile_directory(ephemeral_dir);
    engine
        .load_all_layers_with_progress(|completed, _| load_progress.report_slice_layer(completed))
        .map_err(|error| {
            tracing::warn!(error = %error, "failed to warm-load ANE Shared Expert layers");
            "could not warm-load Apple Neural Engine Shared Expert layers".to_owned()
        })?;
    Ok(engine)
}

fn open_attn_gate_engine(
    model: &Qwen3_5ModelBase,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneAttnGateSliceManifest,
    cache_directory: Option<&Path>,
    load_progress: SliceLoadProgress<'_>,
) -> Result<NeuralEngineAttnGateOverlap, String> {
    let slice_digest = sidecar.slice_cache_digest("in_proj_z", &slice.package_file, slice);
    let (compiled_path, ephemeral_dir) = resolve_dual_prefill_slice(
        sidecar,
        &slice_digest,
        &slice.package_file,
        slice.compiled_package_file.as_deref(),
        "in_proj_z.mlmodelc",
        cache_directory,
    )?;
    let mut gdn_slot_by_decoder_layer = vec![None; sidecar.manifest.layer_count];
    for (slot, &layer_index) in slice.layer_indices.iter().enumerate() {
        gdn_slot_by_decoder_layer[layer_index] = Some(slot);
    }
    let is_pre_scaled_w8a8 = slice.weight_encoding == QwenAnePrefillWeightEncoding::PreScaledW8A8;
    let engine = NeuralEngineAttnGateOverlap::open_compiled(
        &model.runtime,
        compiled_path,
        slice.input_channels,
        slice.output_channels,
        slice.tile_token_count,
        gdn_slot_by_decoder_layer,
        is_pre_scaled_w8a8,
        false,
    )
    .map_err(|error| {
        tracing::warn!(error = %error, "failed to open ANE in_proj_z package");
        "could not open the compiled Apple Neural Engine output-gate package".to_owned()
    })?
    .with_ephemeral_compile_directory(ephemeral_dir);
    engine
        .load_all_layers_with_progress(|completed, _| load_progress.report_slice_layer(completed))
        .map_err(|error| {
            tracing::warn!(error = %error, "failed to warm-load ANE in_proj_z layers");
            "could not warm-load Apple Neural Engine output-gate layers".to_owned()
        })?;
    Ok(engine)
}

fn open_attn_in_engine(
    model: &Qwen3_5ModelBase,
    sidecar: &ValidatedQwenAnePrefillSidecar,
    slice: &QwenAneAttentionInSliceManifest,
    cache_directory: Option<&Path>,
    load_progress: SliceLoadProgress<'_>,
) -> Result<NeuralEngineAttentionInOffload, String> {
    let slice_digest = sidecar.slice_cache_digest("attn_in", &slice.package_file, slice);
    let (compiled_path, ephemeral_dir) = resolve_dual_prefill_slice(
        sidecar,
        &slice_digest,
        &slice.package_file,
        slice.compiled_package_file.as_deref(),
        "attn_in.mlmodelc",
        cache_directory,
    )?;
    let is_pre_scaled_w8a8 = slice.weight_encoding == QwenAnePrefillWeightEncoding::PreScaledW8A8;
    let engine = NeuralEngineAttentionInOffload::open_compiled(
        &model.runtime,
        compiled_path,
        slice.input_channels,
        slice.tile_token_count,
        slice.layer_output_channels.clone(),
        is_pre_scaled_w8a8,
        false,
    )
    .map_err(|error| {
        tracing::warn!(error = %error, "failed to open ANE Attention-IN package");
        "could not open the compiled Apple Neural Engine Attention-IN package".to_owned()
    })?
    .with_ephemeral_compile_directory(ephemeral_dir);
    engine
        .load_all_layers_with_progress(|completed, _| load_progress.report_slice_layer(completed))
        .map_err(|error| {
            tracing::warn!(error = %error, "failed to warm-load ANE Attention-IN layers");
            "could not warm-load Apple Neural Engine Attention-IN layers".to_owned()
        })?;
    Ok(engine)
}
