//! Shared metadata, lock-free live worker telemetry, FP16-to-MLX conversion,
//! and background completion handle for
//! [`super::neural_engine_vision_tower::QwenNeuralEngineVisionTower`]
//! (issues #3660, #3689, #3792, #3793, #3794).

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::{NeuralEngineVisionState, NeuralEngineVisionStatus};
use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::decoder_run::async_vision_encoder_runner::{
    AsyncVisionEncoderRunner, PendingAsyncVisionEncode,
};
use neural_engine_runtime::host_description::current_host_environment;
use runtime_integration::{MlxRuntime, array_from_raw_bytes};
use text_generation::execution_error::TextExecutionError;

use super::ane_sidecar_program_cache::{sanitize_host_key, sidecar_program_cache_entry_directory};
use crate::qwen3_5_core::artifacts::{QwenAneVisionWeightEncoding, ValidatedQwenAneVisionSidecar};
use crate::qwen3_5_core::vision::PendingSingleImageEncode;

pub(super) const ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX: &str = "qwen-ane-vision";

/// Lock-free atomic vision execution counters updated directly on the
/// `"ane-vision-encoder"` worker thread as each image completes (#3794).
#[derive(Debug, Default)]
pub(super) struct SharedAneVisionTelemetry {
    images_encoded_count: AtomicU64,
    visual_tokens_encoded_count: AtomicU64,
    total_encode_ms: AtomicU64,
    has_completed_encode: AtomicBool,
    last_encode_ms: AtomicU64,
    last_bucket_patches: AtomicU32,
    last_visual_token_count: AtomicU32,
    last_queued_bucket_patches: AtomicU32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AneVisionTelemetrySnapshot {
    pub(super) images_encoded_count: u64,
    pub(super) visual_tokens_encoded_count: u64,
    pub(super) total_encode_ms: u64,
    pub(super) last_encode_ms: Option<u64>,
    pub(super) last_bucket_patches: Option<u32>,
    pub(super) last_visual_token_count: Option<u32>,
}

impl SharedAneVisionTelemetry {
    pub(super) fn note_queued_bucket(&self, selected_bucket: u32) {
        self.last_queued_bucket_patches
            .store(selected_bucket, Ordering::Release);
    }

    pub(super) fn last_queued_bucket(&self) -> Option<u32> {
        let bucket = self.last_queued_bucket_patches.load(Ordering::Acquire);
        (bucket > 0).then_some(bucket)
    }

    pub(super) fn record_completed_encode(
        &self,
        selected_bucket: u32,
        merged_tokens: usize,
        encode_elapsed_ms: u64,
    ) {
        let merged_tokens_u32 = u32::try_from(merged_tokens).unwrap_or(u32::MAX);
        self.images_encoded_count.fetch_add(1, Ordering::AcqRel);
        self.visual_tokens_encoded_count
            .fetch_add(u64::from(merged_tokens_u32), Ordering::AcqRel);
        self.total_encode_ms
            .fetch_add(encode_elapsed_ms, Ordering::AcqRel);
        self.last_encode_ms
            .store(encode_elapsed_ms, Ordering::Release);
        self.last_bucket_patches
            .store(selected_bucket, Ordering::Release);
        self.last_visual_token_count
            .store(merged_tokens_u32, Ordering::Release);
        self.has_completed_encode.store(true, Ordering::Release);
    }

    pub(super) fn snapshot(&self) -> AneVisionTelemetrySnapshot {
        let has_completed = self.has_completed_encode.load(Ordering::Acquire);
        AneVisionTelemetrySnapshot {
            images_encoded_count: self.images_encoded_count.load(Ordering::Acquire),
            visual_tokens_encoded_count: self.visual_tokens_encoded_count.load(Ordering::Acquire),
            total_encode_ms: self.total_encode_ms.load(Ordering::Acquire),
            last_encode_ms: has_completed.then(|| self.last_encode_ms.load(Ordering::Acquire)),
            last_bucket_patches: has_completed
                .then(|| self.last_bucket_patches.load(Ordering::Acquire)),
            last_visual_token_count: has_completed
                .then(|| self.last_visual_token_count.load(Ordering::Acquire)),
        }
    }
}

pub(super) struct AneVisionTowerMetadata {
    pub(super) sidecar: ValidatedQwenAneVisionSidecar,
    pub(super) effective_patch_buckets: Vec<usize>,
    pub(super) output_dtype: MlxDtype,
    pub(super) telemetry: Arc<SharedAneVisionTelemetry>,
}

impl AneVisionTowerMetadata {
    pub(super) fn build_status_from_state(
        &self,
        state: &LazyAneVisionState,
        execution_state: NeuralEngineVisionState,
        active_bucket_patches: Option<u32>,
    ) -> NeuralEngineVisionStatus {
        let manifest = &self.sidecar.manifest;
        let loaded_bucket_count = state
            .runner
            .as_ref()
            .map_or(0, AsyncVisionEncoderRunner::loaded_bucket_count);
        let snap = self.telemetry.snapshot();
        NeuralEngineVisionStatus {
            layer_count: u32::try_from(manifest.depth).unwrap_or(u32::MAX),
            weight_encoding: ane_vision_weight_encoding_label(manifest.weight_encoding).to_owned(),
            patch_buckets: self
                .effective_patch_buckets
                .iter()
                .map(|&bucket| u32::try_from(bucket).unwrap_or(u32::MAX))
                .collect(),
            gpu_memory_saved_bytes: self.sidecar.sidecar_payload_bytes,
            state: execution_state,
            active_bucket_patches,
            loaded_bucket_count: u32::try_from(loaded_bucket_count).unwrap_or(u32::MAX),
            images_encoded_count: snap.images_encoded_count,
            visual_tokens_encoded_count: snap.visual_tokens_encoded_count,
            total_encode_ms: snap.total_encode_ms,
            last_encode_ms: snap.last_encode_ms,
            last_bucket_patches: snap.last_bucket_patches,
            last_visual_token_count: snap.last_visual_token_count,
        }
    }

    pub(super) fn emit_progress_status(
        &self,
        progress_reporter: Option<&LoadProgressReporter>,
        state: &mut LazyAneVisionState,
        execution_state: NeuralEngineVisionState,
        active_bucket_patches: Option<u32>,
    ) {
        let status = self.build_status_from_state(state, execution_state, active_bucket_patches);
        // Record `last_emitted_status` only when a live startup progress channel
        // actually accepted `status`; once `start_generation` drops its receiver,
        // `poll_changed_live_status()` must still observe the delta and emit
        // `WorkerEvent::NeuralEngineVisionChanged` to the daemon (#3794).
        if let Some(reporter) = progress_reporter
            && reporter.report_neural_engine_vision(status.clone())
        {
            state.last_emitted_status = Some(status);
        }
    }

    pub(super) fn emit_ready_status(
        &self,
        progress_reporter: Option<&LoadProgressReporter>,
        state: &mut LazyAneVisionState,
    ) {
        self.emit_progress_status(
            progress_reporter,
            state,
            NeuralEngineVisionState::Ready,
            None,
        );
    }
}

pub(super) struct LazyAneVisionState {
    pub(super) compiled_model_path: Option<PathBuf>,
    pub(super) runner: Option<AsyncVisionEncoderRunner>,
    /// Temporary compile directory held alive only when no persistent
    /// `astro_neural_engine_program_cache` directory was configured.
    pub(super) ephemeral_compile_directory: Option<PathBuf>,
    pub(super) last_emitted_status: Option<NeuralEngineVisionStatus>,
    /// Background `.mlpackage -> .mlmodelc` compilation thread spawned during
    /// idle bucket prewarming so the MLX owner thread stays non-blocking (#3799).
    pub(super) background_compiler: Option<JoinHandle<Result<PathBuf, String>>>,
    /// Set by Tier-1 live memory-ceiling reclamation (#3002) so idle
    /// prewarming does not fight a user lowering `maximum_mlx_memory_gb`.
    pub(super) prewarm_suppressed_for_memory_ceiling: bool,
    /// Latched fail-closed when idle compilation or bucket loading fails so the
    /// worker never spins retrying a broken package.
    pub(super) prewarm_failed: bool,
    /// Shared slot where `"ane-vision-encoder"` records a background bucket
    /// load error for the next non-blocking prewarm poll to observe.
    pub(super) prewarm_error: Arc<Mutex<Option<String>>>,
}

impl Drop for LazyAneVisionState {
    fn drop(&mut self) {
        if let Some(compiler_thread) = self.background_compiler.take() {
            let _ = compiler_thread.join();
        }
        self.runner = None;
        if let Some(ephemeral_dir) = self.ephemeral_compile_directory.take() {
            let _ = fs::remove_dir_all(ephemeral_dir);
        }
    }
}

/// In-flight background ANE vision encode handle (#3689, #3792, #3793).
///
/// The `VisionInFlightPauseGuard` is owned by the worker-thread exit hook
/// inside `AsyncVisionEncoderRunner` rather than by this handle, so text-prefill
/// ANE slices resume immediately on the worker thread once Core ML `predict()`
/// returns—while `PendingAsyncVisionEncode::drop` still blocks until that exit
/// hook completes if this handle is dropped early (#3793).
pub(super) struct PendingAneVisionEncode {
    pub(super) pending: PendingAsyncVisionEncode,
    pub(super) state: Rc<RefCell<LazyAneVisionState>>,
    pub(super) metadata: Rc<AneVisionTowerMetadata>,
    pub(super) vision_in_flight_count: Arc<std::sync::atomic::AtomicUsize>,
    pub(super) actual_patches: usize,
    pub(super) merged_tokens: usize,
}

impl PendingSingleImageEncode for PendingAneVisionEncode {
    fn is_ready(&self) -> bool {
        self.pending.is_ready()
    }

    fn finish(
        self: Box<Self>,
        runtime: &MlxRuntime,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError> {
        let PendingAneVisionEncode {
            pending,
            state,
            metadata,
            vision_in_flight_count,
            actual_patches,
            merged_tokens,
        } = *self;
        let encode_outcome = match pending.wait() {
            Ok(outcome) => outcome,
            Err(error) => {
                emit_settled_or_active_vision_status(
                    &metadata,
                    &mut state.borrow_mut(),
                    &vision_in_flight_count,
                    progress_reporter,
                );
                return Err(TextExecutionError::TextModelForward {
                    description: format!("qwen ANE background vision encode failed: {error}"),
                });
            }
        };
        tracing::info!(
            bucket_patches = encode_outcome.bucket_patches,
            actual_patches,
            merged_tokens,
            was_cold_bucket_load = encode_outcome.was_cold_bucket_load,
            bucket_load_ms = encode_outcome.bucket_load_ms,
            predict_ms = encode_outcome.predict_ms,
            pipelined = true,
            "encoded image on Apple Neural Engine vision tower in background"
        );
        emit_settled_or_active_vision_status(
            &metadata,
            &mut state.borrow_mut(),
            &vision_in_flight_count,
            progress_reporter,
        );
        fp16_bits_to_mlx_visual_embeddings(
            runtime,
            &encode_outcome.row_major_fp16,
            merged_tokens,
            metadata.sidecar.manifest.output_channels,
            metadata.output_dtype,
        )
    }
}

pub(super) fn compute_live_vision_execution_state(
    state: &LazyAneVisionState,
    telemetry: &SharedAneVisionTelemetry,
    vision_in_flight_count: &std::sync::atomic::AtomicUsize,
) -> (NeuralEngineVisionState, Option<u32>) {
    if let Some(runner) = state.runner.as_ref()
        && let Some((active_bucket, is_loading)) = runner.active_worker_bucket()
    {
        let exec_state = if is_loading {
            NeuralEngineVisionState::Compiling
        } else {
            NeuralEngineVisionState::Encoding
        };
        return (exec_state, Some(active_bucket));
    }
    if state.background_compiler.is_some() {
        return (
            NeuralEngineVisionState::Compiling,
            telemetry.last_queued_bucket(),
        );
    }
    if vision_in_flight_count.load(Ordering::Acquire) > 0 {
        let queued_bucket = telemetry.last_queued_bucket();
        let is_loaded = match (state.runner.as_ref(), queued_bucket) {
            (Some(runner), Some(bucket)) => runner.is_bucket_loaded(bucket as usize),
            _ => true,
        };
        let exec_state = if is_loaded {
            NeuralEngineVisionState::Encoding
        } else {
            NeuralEngineVisionState::Compiling
        };
        return (exec_state, queued_bucket);
    }
    (NeuralEngineVisionState::Ready, None)
}

fn emit_settled_or_active_vision_status(
    metadata: &AneVisionTowerMetadata,
    state: &mut LazyAneVisionState,
    vision_in_flight_count: &std::sync::atomic::AtomicUsize,
    progress_reporter: Option<&LoadProgressReporter>,
) {
    let (exec_state, active_bucket) =
        compute_live_vision_execution_state(state, &metadata.telemetry, vision_in_flight_count);
    metadata.emit_progress_status(progress_reporter, state, exec_state, active_bucket);
}

pub(super) fn fp16_bits_to_mlx_visual_embeddings(
    runtime: &MlxRuntime,
    row_major_fp16: &[u16],
    merged_tokens: usize,
    output_channels: usize,
    output_dtype: MlxDtype,
) -> Result<MlxArray, TextExecutionError> {
    let merged_tokens_i32 =
        i32::try_from(merged_tokens).map_err(|_| TextExecutionError::InvalidInput {
            description: "merged visual token count exceeds MLX dimension range",
        })?;
    let output_channels_i32 =
        i32::try_from(output_channels).map_err(|_| TextExecutionError::InvalidInput {
            description: "visual output channel count exceeds MLX dimension range",
        })?;
    let raw_fp16_bytes = fp16_bits_as_little_endian_bytes(row_major_fp16);
    let fp16_embeddings = array_from_raw_bytes(
        &raw_fp16_bytes,
        &[merged_tokens_i32, output_channels_i32],
        MlxDtype::Float16,
    )?;
    if output_dtype == MlxDtype::Float16 {
        return Ok(fp16_embeddings);
    }
    // Single-pass `astype` allocates an owned buffer in the text model's
    // embedding dtype (`BFloat16`) without any redundant follow-up copy.
    Ok(runtime.astype(&fp16_embeddings, output_dtype)?)
}

pub(super) fn ane_vision_weight_encoding_label(
    encoding: QwenAneVisionWeightEncoding,
) -> &'static str {
    match encoding {
        QwenAneVisionWeightEncoding::Fp16 => "fp16",
        QwenAneVisionWeightEncoding::DynW8 => "dyn_w8",
        QwenAneVisionWeightEncoding::Fp16AttnDynW8Mlp => "fp16_attn_dyn_w8_mlp",
        QwenAneVisionWeightEncoding::Lut4 => "lut4",
        QwenAneVisionWeightEncoding::Fp16AttnLut4Mlp => "fp16_attn_lut4_mlp",
    }
}

fn fp16_bits_as_little_endian_bytes(fp16_bits: &[u16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(fp16_bits.len() * 2);
    for &half_bits in fp16_bits {
        bytes.extend_from_slice(&half_bits.to_le_bytes());
    }
    bytes
}

pub(super) fn resolve_compiled_vision_program_cache_path(
    astro_neural_engine_program_cache_directory: Option<&Path>,
    manifest_sha256: &str,
    state: &mut LazyAneVisionState,
) -> Result<PathBuf, TextExecutionError> {
    if let Some(astro_neural_engine_program_cache_root) =
        astro_neural_engine_program_cache_directory
    {
        return Ok(sidecar_program_cache_entry_directory(
            astro_neural_engine_program_cache_root,
            ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX,
            manifest_sha256,
        )
        .join("vision_tower.mlmodelc"));
    }
    let short_digest = manifest_sha256.get(..16).unwrap_or(manifest_sha256);
    let host_suffix = sanitize_host_key(current_host_environment().unwrap_or("unknown-host"));
    let ephemeral_root = std::env::temp_dir().join(format!(
        "{ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX}-{short_digest}-{host_suffix}-pid-{}",
        std::process::id()
    ));
    state.ephemeral_compile_directory = Some(ephemeral_root.clone());
    Ok(ephemeral_root.join("vision_tower.mlmodelc"))
}
