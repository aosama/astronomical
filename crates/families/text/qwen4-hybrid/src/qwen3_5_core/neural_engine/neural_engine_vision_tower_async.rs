//! Shared metadata, telemetry, FP16-to-MLX conversion, and in-flight
//! background completion handle for [`super::neural_engine_vision_tower::QwenNeuralEngineVisionTower`]
//! (issues #3660, #3689).

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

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
use super::vision_in_flight_guard::VisionInFlightPauseGuard;
use crate::qwen3_5_core::artifacts::{QwenAneVisionWeightEncoding, ValidatedQwenAneVisionSidecar};
use crate::qwen3_5_core::vision::PendingSingleImageEncode;

pub(super) const ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX: &str = "qwen-ane-vision";

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct AneVisionTelemetryCounters {
    pub(super) images_encoded_count: u64,
    pub(super) visual_tokens_encoded_count: u64,
    pub(super) total_encode_ms: u64,
    pub(super) last_encode_ms: Option<u64>,
    pub(super) last_bucket_patches: Option<u32>,
    pub(super) last_visual_token_count: Option<u32>,
}

pub(super) struct AneVisionTowerMetadata {
    pub(super) sidecar: ValidatedQwenAneVisionSidecar,
    pub(super) effective_patch_buckets: Vec<usize>,
    pub(super) output_dtype: MlxDtype,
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
            images_encoded_count: state.telemetry.images_encoded_count,
            visual_tokens_encoded_count: state.telemetry.visual_tokens_encoded_count,
            total_encode_ms: state.telemetry.total_encode_ms,
            last_encode_ms: state.telemetry.last_encode_ms,
            last_bucket_patches: state.telemetry.last_bucket_patches,
            last_visual_token_count: state.telemetry.last_visual_token_count,
        }
    }

    pub(super) fn emit_progress_status(
        &self,
        progress_reporter: Option<&LoadProgressReporter>,
        state: &LazyAneVisionState,
        execution_state: NeuralEngineVisionState,
        active_bucket_patches: Option<u32>,
    ) {
        if let Some(reporter) = progress_reporter {
            reporter.report_neural_engine_vision(self.build_status_from_state(
                state,
                execution_state,
                active_bucket_patches,
            ));
        }
    }

    pub(super) fn emit_ready_status(
        &self,
        progress_reporter: Option<&LoadProgressReporter>,
        state: &LazyAneVisionState,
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
    pub(super) telemetry: AneVisionTelemetryCounters,
}

impl Drop for LazyAneVisionState {
    fn drop(&mut self) {
        self.runner = None;
        if let Some(ephemeral_dir) = self.ephemeral_compile_directory.take() {
            let _ = fs::remove_dir_all(ephemeral_dir);
        }
    }
}

/// In-flight background ANE vision encode handle (#3689).
///
/// Field declaration order is a safety invariant: `pending` MUST precede
/// `_pause_guard` so Rust drops and drains `pending` on early cancellation or
/// error BEFORE `_pause_guard` decrements `vision_in_flight_count` back to `0`.
pub(super) struct PendingAneVisionEncode {
    pub(super) pending: PendingAsyncVisionEncode,
    pub(super) _pause_guard: VisionInFlightPauseGuard,
    pub(super) state: Rc<RefCell<LazyAneVisionState>>,
    pub(super) metadata: Rc<AneVisionTowerMetadata>,
    pub(super) selected_bucket: usize,
    pub(super) actual_patches: usize,
    pub(super) merged_tokens: usize,
}

impl PendingSingleImageEncode for PendingAneVisionEncode {
    fn finish(
        self: Box<Self>,
        runtime: &MlxRuntime,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError> {
        let PendingAneVisionEncode {
            pending,
            _pause_guard,
            state,
            metadata,
            selected_bucket,
            actual_patches,
            merged_tokens,
        } = *self;
        let encode_result = pending.wait();
        // Release the ANE exclusion latch immediately once `predict()` exits
        // so subsequent text-prefill spans can resume Dual ANE + GPU overlap.
        drop(_pause_guard);
        let encode_outcome = match encode_result {
            Ok(outcome) => outcome,
            Err(error) => {
                metadata.emit_ready_status(progress_reporter, &state.borrow());
                return Err(TextExecutionError::TextModelForward {
                    description: format!("qwen ANE background vision encode failed: {error}"),
                });
            }
        };
        let selected_bucket_u32 = u32::try_from(selected_bucket).unwrap_or(u32::MAX);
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
        {
            let mut state_mut = state.borrow_mut();
            record_ane_vision_encode(
                &mut state_mut.telemetry,
                selected_bucket_u32,
                merged_tokens,
                encode_outcome.predict_ms,
            );
            metadata.emit_ready_status(progress_reporter, &state_mut);
        }
        fp16_bits_to_mlx_visual_embeddings(
            runtime,
            &encode_outcome.row_major_fp16,
            merged_tokens,
            metadata.sidecar.manifest.output_channels,
            metadata.output_dtype,
        )
    }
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

pub(super) fn record_ane_vision_encode(
    telemetry: &mut AneVisionTelemetryCounters,
    selected_bucket: u32,
    merged_tokens: usize,
    encode_elapsed_ms: u64,
) {
    let merged_tokens_u32 = u32::try_from(merged_tokens).unwrap_or(u32::MAX);
    telemetry.images_encoded_count = telemetry.images_encoded_count.saturating_add(1);
    telemetry.visual_tokens_encoded_count = telemetry
        .visual_tokens_encoded_count
        .saturating_add(u64::from(merged_tokens_u32));
    telemetry.total_encode_ms = telemetry.total_encode_ms.saturating_add(encode_elapsed_ms);
    telemetry.last_encode_ms = Some(encode_elapsed_ms);
    telemetry.last_bucket_patches = Some(selected_bucket);
    telemetry.last_visual_token_count = Some(merged_tokens_u32);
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
