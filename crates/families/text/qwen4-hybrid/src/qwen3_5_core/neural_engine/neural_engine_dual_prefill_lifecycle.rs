//! Dual-engine Apple Neural Engine prefill sidecar admission, attachment, and
//! telemetry settlement for Qwen4 `concurrent_overlap` (`Shared Expert` FP16 +
//! GDN `in_proj_z` `PreScaledW8A8`, `70` slots `< 90`, `1.10×` GPU) and
//! upgraded `thermal_offload` (`Attention-IN` + `Shared Expert`, `80` slots
//! `< 90`, `37%` prompt FLOPs at `0.98×` GPU) (issues #3662, #3691).

use std::path::Path;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::NeuralEnginePrefillStatus;
use neural_engine_runtime::host_description::apple_silicon_generation;

use super::neural_engine_dual_prefill_loading::{
    SliceLoadProgress, load_attention_in_and_optional_shared_expert,
    load_concurrent_overlap_engines,
};
use super::neural_engine_mixer_out_lifecycle::{
    check_apple_silicon_generation_gate, check_thermal_offload_memory_admission,
    update_hybrid_prefill_status_counters,
};
use crate::qwen3_5_core::artifacts::{
    QwenAneAttentionInSliceManifest, QwenAneAttnGateSliceManifest,
    QwenAneSharedExpertSliceManifest, ValidatedQwenAnePrefillSidecar,
};
use crate::qwen3_5_core::model::attention::attention_in_engine::AttentionInEngine;
use crate::qwen3_5_core::model::attention::shared_expert_engine::SharedExpertOverlapEngine;
use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;

/// Process-wide safety ceiling under macOS's `~119` ANE handle limit (issue #3662).
const MAXIMUM_PREFILL_ANE_SLOTS: usize = 89;
/// Shared ping-pong IOSurface pair budget for `Shared Expert` / `in_proj_z` / `Attention-IN`.
const SHARED_EXPERT_SURFACE_BYTES: u64 = 8 * 1_024 * 1_024;
const ATTN_GATE_SURFACE_BYTES: u64 = 12 * 1_024 * 1_024;
const ATTN_IN_SURFACE_BYTES: u64 = 52 * 1_024 * 1_024;

const SHARED_EXPERT_FLOPS_PERCENT: u32 = 4;
const CONCURRENT_OVERLAP_FLOPS_PERCENT: u32 = 14;
const CONCURRENT_OVERLAP_ALL_LAYERS_FLOPS_PERCENT: u32 = 17;
const ATTN_IN_FLOPS_PERCENT: u32 = 33;
const ATTN_IN_PLUS_SHARED_EXPERT_FLOPS_PERCENT: u32 = 37;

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
            "this hybrid model does not include Apple Neural Engine Shared Expert slices"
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
/// `PreScaledW8A8`, `<= 70` ANE slots) onto `model`, compiling both packages
/// concurrently and warm-loading layer functions in parallel (#3662, #3691).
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
    let (se_engine, gate_engine) = load_concurrent_overlap_engines(
        model,
        sidecar,
        shared_expert,
        usable_attn_gate,
        cache_directory,
        &load_progress,
    )?;
    let mut loaded_layers = se_engine.telemetry_snapshot().loaded_layer_count;
    let mut slice_name = "shared_expert".to_owned();
    let mut weight_encoding = shared_expert.weight_encoding.wire_label().to_owned();
    let mut flops_percent = SHARED_EXPERT_FLOPS_PERCENT;
    if let (Some(attn_gate), Some(gate_engine)) = (usable_attn_gate, gate_engine) {
        loaded_layers =
            loaded_layers.saturating_add(gate_engine.telemetry_snapshot().loaded_layer_count);
        slice_name = "shared_expert+in_proj_z".to_owned();
        weight_encoding = format!(
            "{}+{}",
            shared_expert.weight_encoding.wire_label(),
            attn_gate.weight_encoding.wire_label()
        );
        flops_percent = if attn_gate.layer_indices.len() >= sidecar.manifest.layer_count {
            CONCURRENT_OVERLAP_ALL_LAYERS_FLOPS_PERCENT
        } else {
            CONCURRENT_OVERLAP_FLOPS_PERCENT
        };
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
    let (attn_engine, se_engine) = load_attention_in_and_optional_shared_expert(
        model,
        sidecar,
        attn_in,
        pair_shared_expert,
        cache_directory,
        &load_progress,
    )?;
    let mut loaded_layers = attn_engine.telemetry_snapshot().loaded_layer_count;
    let mut slice_name = "attn_in".to_owned();
    let mut weight_encoding = attn_in.weight_encoding.wire_label().to_owned();
    let mut flops_percent = ATTN_IN_FLOPS_PERCENT;
    if let (Some(shared_expert), Some(se_engine)) = (pair_shared_expert, se_engine) {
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
    poll_dual_prefill_counters(model, current_status)
}

/// Read-only live counter poll for active dual-engine prefill slices mid-request
/// without mutating or releasing active handles (#3794).
pub(crate) fn poll_dual_prefill_counters(
    model: &Qwen3_5ModelBase,
    current_status: &NeuralEnginePrefillStatus,
) -> Option<NeuralEnginePrefillStatus> {
    let se_snap = model
        .optional_accelerators
        .shared_expert_overlap_engine
        .as_ref()
        .filter(|e| !e.has_failed())
        .map(|e| e.telemetry_snapshot());
    let attn_snap = model
        .optional_accelerators
        .attention_in_engine
        .as_ref()
        .filter(|e| !e.has_failed())
        .map(|e| e.telemetry_snapshot());
    if se_snap.is_none() && attn_snap.is_none() {
        return None;
    }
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
