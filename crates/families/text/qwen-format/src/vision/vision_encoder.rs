//! Hardware-agnostic vision encoder boundary shared by the MLX GPU
//! [`super::Qwen3_5VisionModel`] and Apple Neural Engine sidecar runners in
//! `qwen-model-core` (issue #3660).
//!
//! Keeping this trait in `qwen-core` lets `visual_embeddings_runtime` execute
//! both GPU and ANE vision backends identically while `qwen-core` stays free
//! of `neural-engine` / Core ML dependencies.

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::NeuralEngineVisionStatus;
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
use runtime_integration::MlxRuntime;

use super::{ProcessedImage, Qwen3_5VisionModel, TextExecutionError};

/// Handle to one image currently encoding on a background hardware thread
/// (such as the Apple Neural Engine vision worker) while the GPU prefills
/// earlier prompt spans concurrently (issue #3689).
pub trait PendingSingleImageEncode {
    /// Non-blocking check returning `true` when the background worker has
    /// already finished encoding this image so multiple ready images can be
    /// coalesced into one wider GPU prefill span (#3792).
    fn is_ready(&self) -> bool {
        false
    }

    /// Blocks until the background vision encode finishes, converts the
    /// embeddings into the model's `MlxArray` dtype, and emits settled
    /// telemetry to `progress_reporter`.
    fn finish(
        self: Box<Self>,
        runtime: &MlxRuntime,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError>;
}

/// Encodes one CPU-preprocessed Qwen3.5 / Qwen4 image into merged `[N_vis, out_hidden_size]`
/// visual embeddings ready to inject into text prefill and persist to `astro_ssd_prompt_cache`.
pub trait Qwen3_5VisionEncoder: std::fmt::Debug {
    /// Encodes one image while emitting optional live execution telemetry (such
    /// as Apple Neural Engine bucket compilation and per-image latency).
    fn encode_single_image(
        &self,
        runtime: &MlxRuntime,
        compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError>;

    /// Whether this vision encoder can run an image on a separate hardware
    /// engine in the background while MLX GPU prefills earlier prompt spans.
    fn supports_async_background_encode(&self) -> bool {
        false
    }

    /// Dispatches one image onto the encoder's background hardware worker so
    /// the calling thread can immediately resume MLX GPU prompt prefill.
    fn submit_single_image_background(
        &self,
        _processed_image: &ProcessedImage,
        _progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<Box<dyn PendingSingleImageEncode>, TextExecutionError> {
        Err(TextExecutionError::InvalidInput {
            description: "vision encoder does not support asynchronous background encoding",
        })
    }

    /// Dispatches one image onto the background hardware worker with an
    /// optional cooperative cancellation flag shared by a multi-image lookahead
    /// queue (#3792).
    fn submit_single_image_background_cancellable(
        &self,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
        _cancel_token: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Box<dyn PendingSingleImageEncode>, TextExecutionError> {
        self.submit_single_image_background(processed_image, progress_reporter)
    }

    /// Snapshot of Apple Neural Engine vision capabilities and session totals,
    /// or `None` when the vision tower runs on the GPU.
    fn neural_engine_vision_status(&self) -> Option<NeuralEngineVisionStatus> {
        None
    }

    /// Resident unified-memory weight payload currently held by this encoder.
    fn resident_payload_bytes(&self) -> u64;

    /// Total weight payload of this vision tower on disk (resident or lazy).
    fn tower_payload_bytes(&self) -> u64;

    /// Releases resident weights/handles after an image request settles so
    /// subsequent text turns hold zero vision weight residency.
    fn release_used_weights(&mut self, runtime: &MlxRuntime) -> Result<bool, TextExecutionError>;
}

impl Qwen3_5VisionEncoder for Qwen3_5VisionModel {
    fn encode_single_image(
        &self,
        runtime: &MlxRuntime,
        compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
        processed_image: &ProcessedImage,
        _progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError> {
        self.forward(
            runtime,
            compiled_elementwise_graphs,
            std::slice::from_ref(processed_image),
        )
    }

    fn resident_payload_bytes(&self) -> u64 {
        Qwen3_5VisionModel::resident_payload_bytes(self)
    }

    fn tower_payload_bytes(&self) -> u64 {
        Qwen3_5VisionModel::tower_payload_bytes(self)
    }

    fn release_used_weights(&mut self, runtime: &MlxRuntime) -> Result<bool, TextExecutionError> {
        Qwen3_5VisionModel::release_used_weights(self, runtime)
    }
}
