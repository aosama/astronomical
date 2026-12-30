//! What a loaded model's pre-baked Apple Neural Engine vision tower is doing
//! and how much visual work it has offloaded from the GPU since load.

use serde::{Deserialize, Serialize};

/// Live execution state of an Apple Neural Engine vision tower.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NeuralEngineVisionState {
    /// Compiled package or sidecar is ready; buckets load lazily on demand.
    Ready,
    /// Portable `.mlpackage` is compiling into `astro_neural_engine_program_cache`.
    Compiling,
    /// An image is actively executing through the Neural Engine vision blocks.
    Encoding,
}

/// Telemetry and hardware capabilities reported for a loaded model whose vision
/// tower runs on the Apple Neural Engine (issue #3664).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct NeuralEngineVisionStatus {
    /// Number of Vision Transformer blocks executing on the Apple Neural Engine.
    pub layer_count: u32,
    /// Weight precision compiled into the ANE vision program (`"fp16"` or `"dyn_w8"`).
    pub weight_encoding: String,
    /// Patch bucket capacities compiled into the multi-function ANE package.
    pub patch_buckets: Vec<u32>,
    /// Bytes of vision weights kept out of MLX unified GPU memory by offloading to ANE.
    pub gpu_memory_saved_bytes: u64,
    /// Current execution state of the ANE vision tower.
    pub state: NeuralEngineVisionState,
    /// Patch bucket actively compiling or encoding, when non-idle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_bucket_patches: Option<u32>,
    /// Number of Core ML bucket handles currently resident (`0` once released idle).
    pub loaded_bucket_count: u32,
    /// Total images encoded on the Apple Neural Engine since this model loaded.
    pub images_encoded_count: u64,
    /// Total merged visual tokens produced on the Apple Neural Engine since load.
    pub visual_tokens_encoded_count: u64,
    /// Cumulative ANE vision encode wall-clock duration in milliseconds since load.
    pub total_encode_ms: u64,
    /// Wall-clock duration in milliseconds of the most recent ANE image encode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_encode_ms: Option<u64>,
    /// Patch bucket selected for the most recent ANE image encode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_bucket_patches: Option<u32>,
    /// Merged visual tokens produced by the most recent ANE image encode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_visual_token_count: Option<u32>,
}

impl NeuralEngineVisionStatus {
    /// Constructs a settled (`Ready`) status with zero session counters and no
    /// active bucket handle.
    #[must_use]
    pub fn ready(
        layer_count: u32,
        weight_encoding: impl Into<String>,
        patch_buckets: Vec<u32>,
        gpu_memory_saved_bytes: u64,
    ) -> Self {
        Self {
            layer_count,
            weight_encoding: weight_encoding.into(),
            patch_buckets,
            gpu_memory_saved_bytes,
            state: NeuralEngineVisionState::Ready,
            active_bucket_patches: None,
            loaded_bucket_count: 0,
            images_encoded_count: 0,
            visual_tokens_encoded_count: 0,
            total_encode_ms: 0,
            last_encode_ms: None,
            last_bucket_patches: None,
            last_visual_token_count: None,
        }
    }
}

#[cfg(test)]
#[path = "neural_engine_vision_status_tests.rs"]
mod tests;
