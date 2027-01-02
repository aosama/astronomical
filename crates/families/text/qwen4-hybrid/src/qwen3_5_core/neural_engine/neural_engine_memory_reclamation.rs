//! Active Apple Neural Engine wired-memory accounting and 3-tier reclamation
//! primitives for `Qwen3_5ModelBase` and `Qwen3_5OptionalAccelerators`
//! (issue #3002).
//!
//! Keeps wired ANE accounting (`neural_engine_wired_bytes`), Tier 1 idle
//! vision-bucket and `PageAlignedFp16Pool` slab trimming, and Tier 2 handle
//! release cleanly isolated from MLX weight loading and forward execution.

use std::sync::atomic::Ordering;

use crate::qwen3_5_core::artifacts::ValidatedQwenAnePrefillSidecar;
use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model::loading::optional_accelerators::Qwen3_5OptionalAccelerators;
use crate::qwen3_5_core::neural_engine::neural_engine_vision_tower::QwenVisionTowerBackend;
use crate::qwen3_5_core::vision::Qwen3_5VisionEncoder;

const SHARED_EXPERT_SURFACE_BYTES: u64 = 8 * 1_024 * 1_024;
const ATTN_GATE_SURFACE_BYTES: u64 = 12 * 1_024 * 1_024;
const ATTN_IN_SURFACE_BYTES: u64 = 52 * 1_024 * 1_024;
const MIXER_OUT_SURFACE_BYTES: u64 = 12 * 1_024 * 1_024;

impl Qwen3_5ModelBase {
    /// Total live wired bytes currently held by attached Apple Neural Engine
    /// programs and IOSurfaces (`0` when no ANE vision buckets or prefill
    /// layers are resident, #3002).
    #[must_use]
    pub fn active_neural_engine_wired_bytes(&self) -> u64 {
        let vision_wired_bytes = self.active_ane_vision_wired_bytes();
        let prefill_wired_bytes = active_ane_prefill_wired_bytes_for(&self.optional_accelerators);
        vision_wired_bytes.saturating_add(prefill_wired_bytes)
    }

    /// Whether any Apple Neural Engine text-prefill engine handle is currently
    /// attached to this model base.
    #[must_use]
    pub fn has_attached_neural_engine_prefill_handles(&self) -> bool {
        has_attached_prefill_handles_for(&self.optional_accelerators)
    }

    /// Required ANE text-prefill program + IOSurface bytes for live memory
    /// ceiling admission checks (both Tier 2 stand-down and Tier 3 re-admission).
    #[must_use]
    pub fn neural_engine_prefill_admission_program_bytes(&self) -> u64 {
        prefill_admission_program_bytes_for(&self.optional_accelerators)
    }

    /// Tier 1 reclamation on a live memory-ceiling drop (#3002): releases idle
    /// warm ANE vision LRU buckets (when no background vision encode is active)
    /// and clears idle `PageAlignedFp16Pool` output slabs without unloading
    /// compiled ANE text-prefill layers.
    pub fn trim_idle_neural_engine_tier1_memory(&mut self) -> bool {
        let mut reclaimed_any = false;
        let vision_is_idle = self
            .optional_accelerators
            .vision_in_flight_count
            .load(Ordering::Acquire)
            == 0;
        if let Some(QwenVisionTowerBackend::NeuralEngine(ane_vision)) = self.vision_model.as_mut() {
            // Suppress idle vision bucket prewarming before releasing buckets so
            // the idle prewarm loop does not immediately reload reclaimed buckets
            // under a lowered memory ceiling (#3002, #3799).
            ane_vision.suppress_idle_prewarm_for_memory_ceiling();
            if vision_is_idle
                && ane_vision.loaded_bucket_count() > 0
                && matches!(ane_vision.release_used_weights(&self.runtime), Ok(true))
            {
                reclaimed_any = true;
            }
        }
        clear_idle_prefill_output_slab_pools(&self.optional_accelerators);
        reclaimed_any
    }

    /// Re-enables idle ANE vision bucket prewarming after `maximum_mlx_memory_gb`
    /// rises following a Tier-1 stand-down (#3002, #3799).
    pub fn resume_idle_ane_vision_prewarm_if_present(&self) {
        if let Some(vision_backend) = self.vision_model.as_ref() {
            vision_backend.resume_idle_prewarm_after_memory_ceiling_raise();
        }
    }

    /// Tier 2 reclamation (#3002): releases every attached Apple Neural Engine
    /// text-prefill layer handle and drops the runner wrappers so macOS `aned`
    /// can unwire their weights and IOSurfaces immediately.
    pub fn release_all_neural_engine_prefill_handles(&mut self) -> usize {
        release_all_prefill_handles_for(&mut self.optional_accelerators)
    }

    /// Pauses or resumes every attached ANE text-prefill engine without
    /// dropping in-flight borrows (used when a ceiling drop lands mid-request
    /// before Tier 2 handle release settles at request end, #3002).
    pub fn set_all_neural_engine_prefill_paused(&self, is_paused: bool) {
        set_all_prefill_paused_for(&self.optional_accelerators, is_paused);
        self.set_neural_engine_mlp_prefill_paused(is_paused);
        self.set_neural_engine_output_gate_paused(is_paused);
    }

    fn active_ane_vision_wired_bytes(&self) -> u64 {
        let Some(QwenVisionTowerBackend::NeuralEngine(ane_vision)) = self.vision_model.as_ref()
        else {
            return 0;
        };
        if ane_vision.loaded_bucket_count() == 0 {
            return 0;
        }
        ane_vision.tower_payload_bytes()
    }
}

pub(crate) fn has_attached_prefill_handles_for(acc: &Qwen3_5OptionalAccelerators) -> bool {
    acc.shared_expert_overlap_engine.is_some()
        || acc.attention_in_engine.is_some()
        || acc.mixer_out_engine.is_some()
        || acc.neural_engine_mlp_prefill.is_some()
        || acc.output_gate_engine.is_some()
}

pub(crate) fn prefill_admission_program_bytes_for(acc: &Qwen3_5OptionalAccelerators) -> u64 {
    if let Some(mlp_prefill) = acc.neural_engine_mlp_prefill.as_ref() {
        return mlp_prefill.measured_program_bytes();
    }
    if let Some(sidecar) = acc.ane_prefill_sidecar.as_ref() {
        return sidecar_planned_program_bytes(sidecar);
    }
    0
}

pub(crate) fn clear_idle_prefill_output_slab_pools(acc: &Qwen3_5OptionalAccelerators) {
    if let Some(se_engine) = acc.shared_expert_overlap_engine.as_ref() {
        se_engine.clear_output_slab_pool();
    }
    if let Some(attn_engine) = acc.attention_in_engine.as_ref() {
        attn_engine.clear_output_slab_pool();
    }
    if let Some(mixer_engine) = acc.mixer_out_engine.as_ref() {
        mixer_engine.clear_output_slab_pool();
    }
}

pub(crate) fn release_all_prefill_handles_for(acc: &mut Qwen3_5OptionalAccelerators) -> usize {
    let mut released_layers = 0_usize;
    if let Some(se_engine) = acc.shared_expert_overlap_engine.take() {
        released_layers = released_layers.saturating_add(se_engine.release_loaded_layers());
    }
    if let Some(attn_engine) = acc.attention_in_engine.take() {
        released_layers = released_layers.saturating_add(attn_engine.release_loaded_layers());
    }
    if let Some(mixer_engine) = acc.mixer_out_engine.take() {
        released_layers = released_layers.saturating_add(mixer_engine.release_loaded_layers());
    }
    if acc.neural_engine_mlp_prefill.take().is_some() {
        released_layers = released_layers.saturating_add(1);
    }
    if acc.output_gate_engine.take().is_some() {
        released_layers = released_layers.saturating_add(1);
    }
    released_layers
}

pub(crate) fn set_all_prefill_paused_for(acc: &Qwen3_5OptionalAccelerators, is_paused: bool) {
    if let Some(se_engine) = acc.shared_expert_overlap_engine.as_ref() {
        se_engine.set_paused(is_paused);
    }
    if let Some(attn_engine) = acc.attention_in_engine.as_ref() {
        attn_engine.set_paused(is_paused);
    }
    if let Some(mixer_engine) = acc.mixer_out_engine.as_ref() {
        mixer_engine.set_paused(is_paused);
    }
}

pub(crate) fn active_ane_prefill_wired_bytes_for(acc: &Qwen3_5OptionalAccelerators) -> u64 {
    let dense_bytes = acc
        .neural_engine_mlp_prefill
        .as_ref()
        .map_or(0, |mlp_prefill| mlp_prefill.measured_program_bytes());
    let se_loaded = acc
        .shared_expert_overlap_engine
        .as_ref()
        .is_some_and(|engine| engine.telemetry_snapshot().loaded_layer_count > 0);
    let attn_loaded = acc
        .attention_in_engine
        .as_ref()
        .is_some_and(|engine| engine.telemetry_snapshot().loaded_layer_count > 0);
    let mixer_loaded = acc
        .mixer_out_engine
        .as_ref()
        .is_some_and(|engine| engine.telemetry_snapshot().loaded_layer_count > 0);
    let hybrid_bytes = if se_loaded || attn_loaded || mixer_loaded {
        let sidecar_bytes = acc
            .ane_prefill_sidecar
            .as_ref()
            .map_or(0, |sidecar| sidecar.sidecar_payload_bytes);
        let mut surface_bytes = 0_u64;
        if se_loaded {
            surface_bytes = surface_bytes.saturating_add(SHARED_EXPERT_SURFACE_BYTES);
        }
        if attn_loaded {
            let attn_surface = if acc
                .ane_prefill_sidecar
                .as_ref()
                .is_some_and(|sidecar| sidecar.manifest.attn_in.is_some())
            {
                ATTN_IN_SURFACE_BYTES
            } else {
                ATTN_GATE_SURFACE_BYTES
            };
            surface_bytes = surface_bytes.saturating_add(attn_surface);
        }
        if mixer_loaded {
            surface_bytes = surface_bytes.saturating_add(MIXER_OUT_SURFACE_BYTES);
        }
        sidecar_bytes.saturating_add(surface_bytes)
    } else {
        0
    };
    dense_bytes.saturating_add(hybrid_bytes)
}

pub(crate) fn sidecar_planned_program_bytes(sidecar: &ValidatedQwenAnePrefillSidecar) -> u64 {
    let manifest = &sidecar.manifest;
    let surface_bytes = if manifest.shared_expert.is_some() {
        let companion_surface = if manifest.attn_in.is_some() {
            ATTN_IN_SURFACE_BYTES
        } else if manifest.attn_gate.is_some() {
            ATTN_GATE_SURFACE_BYTES
        } else {
            0
        };
        SHARED_EXPERT_SURFACE_BYTES + companion_surface
    } else if manifest.attn_in.is_some() {
        ATTN_IN_SURFACE_BYTES
    } else if manifest.mixer_out.is_some() {
        MIXER_OUT_SURFACE_BYTES
    } else {
        0
    };
    sidecar.sidecar_payload_bytes.saturating_add(surface_bytes)
}

#[cfg(test)]
#[path = "neural_engine_memory_reclamation_tests.rs"]
mod tests;
