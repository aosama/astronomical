//! Unified vision tower enum (`MlxGpu` vs `NeuralEngine`) for `Qwen3_5ModelBase`
//! (issues #3660, #3689, #3794).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use engine_core::inference_engine::NeuralEngineVisionPrewarmStep;
use ipc_protocol::NeuralEngineVisionStatus;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::QwenNeuralEngineVisionTower;
use crate::qwen3_5_core::vision::{Qwen3_5VisionEncoder, Qwen3_5VisionModel};

/// Unified vision tower owner for `Qwen3_5ModelBase`: either the traditional
/// MLX GPU safetensors tower or a pre-baked Apple Neural Engine sidecar.
#[derive(Debug)]
pub enum QwenVisionTowerBackend {
    MlxGpu(Box<Qwen3_5VisionModel>),
    NeuralEngine(Box<QwenNeuralEngineVisionTower>),
}

impl QwenVisionTowerBackend {
    #[must_use]
    pub fn as_encoder(&self) -> &dyn Qwen3_5VisionEncoder {
        match self {
            Self::MlxGpu(vision_model) => vision_model.as_ref(),
            Self::NeuralEngine(ane_vision_tower) => ane_vision_tower.as_ref(),
        }
    }

    #[must_use]
    pub fn is_neural_engine(&self) -> bool {
        matches!(self, Self::NeuralEngine(_))
    }

    /// Supplies the daemon's `astro_neural_engine_program_cache` directory for
    /// compiling portable `.mlpackage` vision sidecars once per host.
    pub fn set_astro_neural_engine_program_cache_directory(
        &mut self,
        astro_neural_engine_program_cache_directory: Option<PathBuf>,
    ) {
        if let Self::NeuralEngine(ane_vision_tower) = self {
            ane_vision_tower.set_astro_neural_engine_program_cache_directory(
                astro_neural_engine_program_cache_directory,
            );
        }
    }

    /// Shares the model's background ANE vision in-flight counter so
    /// concurrent text-prefill ANE engines pause automatically while vision
    /// runs on `"ane-vision-encoder"` (#3689).
    pub fn set_vision_in_flight_counter(&mut self, vision_in_flight_count: Arc<AtomicUsize>) {
        if let Self::NeuralEngine(ane_vision_tower) = self {
            ane_vision_tower.set_vision_in_flight_counter(vision_in_flight_count);
        }
    }

    /// Temporarily pauses background vision <-> prefill pipelining so one
    /// loaded model can run interleaved serial vs pipelined A-B-A benchmarks
    /// on identical requests (#3689). Serving leaves this unset (`false`).
    pub fn set_async_background_encode_paused_for_measurement(&self, is_paused: bool) {
        if let Self::NeuralEngine(ane_vision_tower) = self {
            ane_vision_tower.set_async_background_encode_paused_for_measurement(is_paused);
        }
    }

    #[must_use]
    pub fn resident_payload_bytes(&self) -> u64 {
        self.as_encoder().resident_payload_bytes()
    }

    #[must_use]
    pub fn tower_payload_bytes(&self) -> u64 {
        self.as_encoder().tower_payload_bytes()
    }

    /// Polls any changed Apple Neural Engine vision status (such as background
    /// pipelined image completions or transition back to `Ready`) so
    /// `/v1/status` updates live during prompt prefill (#3794).
    #[must_use]
    pub fn poll_changed_live_status(&self) -> Option<NeuralEngineVisionStatus> {
        match self {
            Self::MlxGpu(_) => None,
            Self::NeuralEngine(ane_vision_tower) => ane_vision_tower.poll_changed_live_status(),
        }
    }

    /// Advances non-blocking idle Apple Neural Engine vision bucket prewarming
    /// one step between requests (#3799).
    #[must_use]
    pub fn advance_idle_bucket_prewarm(&self) -> NeuralEngineVisionPrewarmStep {
        match self {
            Self::MlxGpu(_) => NeuralEngineVisionPrewarmStep::DONE,
            Self::NeuralEngine(ane_vision_tower) => ane_vision_tower.advance_idle_bucket_prewarm(),
        }
    }

    /// Re-enables idle ANE vision bucket prewarming after a live memory ceiling
    /// raise (#3002, #3799).
    pub fn resume_idle_prewarm_after_memory_ceiling_raise(&self) {
        if let Self::NeuralEngine(ane_vision_tower) = self {
            ane_vision_tower.resume_idle_prewarm_after_memory_ceiling_raise();
        }
    }

    pub fn release_used_weights(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<bool, TextExecutionError> {
        match self {
            Self::MlxGpu(vision_model) => vision_model.release_used_weights(runtime),
            Self::NeuralEngine(ane_vision_tower) => ane_vision_tower.release_used_weights(runtime),
        }
    }
}
