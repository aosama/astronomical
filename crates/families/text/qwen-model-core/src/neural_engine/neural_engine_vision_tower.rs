//! Pre-baked Apple Neural Engine Vision Transformer backend for hybrid Qwen3.5
//! and Qwen4 models (issue #3660).
//!
//! Keeps Core ML compilation, `astro_neural_engine_program_cache` staging,
//! fail-closed `off_ane == 0` placement verification, and IOSurface execution
//! completely separated from MLX GPU vision graph assembly. Text-only sessions
//! load zero vision buckets; image requests run all ViT blocks and the `2x2`
//! spatial merger on `CoreMlComputeUnits::CpuAndNeuralEngine` (GPU rail = `0 W`)
//! and release resident bucket handles once visual embeddings settle into
//! `astro_ssd_prompt_cache`.

use std::cell::RefCell;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use engine_core::inference_engine::LoadProgressReporter;
use ipc_protocol::{NeuralEngineVisionState, NeuralEngineVisionStatus};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use neural_engine::core_ml::{CoreMlComputeUnits, compile_model_to};
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::documents::vision_tower::VisionTowerShape;
use neural_engine_runtime::host_description::current_host_environment;
use runtime_integration::{MlxRuntime, array_from_raw_bytes};
use text_generation::execution_error::TextExecutionError;

use crate::artifacts::{QwenAneVisionWeightEncoding, ValidatedQwenAneVisionSidecar};
use crate::vision::{ProcessedImage, Qwen3_5VisionEncoder, Qwen3_5VisionModel};

const ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX: &str = "qwen-ane-vision";
const NEURAL_ENGINE_PROGRAM_ROOT_DIRECTORY_NAME: &str = "neural-engine-programs";
const ANE_SIDECAR_PROGRAM_SUBDIRECTORY_NAME: &str = "sidecars";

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

    #[must_use]
    pub fn resident_payload_bytes(&self) -> u64 {
        self.as_encoder().resident_payload_bytes()
    }

    #[must_use]
    pub fn tower_payload_bytes(&self) -> u64 {
        self.as_encoder().tower_payload_bytes()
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

#[derive(Clone, Copy, Debug, Default)]
struct AneVisionTelemetryCounters {
    images_encoded_count: u64,
    visual_tokens_encoded_count: u64,
    total_encode_ms: u64,
    last_encode_ms: Option<u64>,
    last_bucket_patches: Option<u32>,
    last_visual_token_count: Option<u32>,
}

struct LazyAneVisionState {
    compiled_model_path: Option<PathBuf>,
    runner: Option<VisionEncoderRunner>,
    /// Temporary compile directory held alive only when no persistent
    /// `astro_neural_engine_program_cache` directory was configured.
    ephemeral_compile_directory: Option<PathBuf>,
    telemetry: AneVisionTelemetryCounters,
}

/// Pre-baked Apple Neural Engine vision encoder bound to a hybrid Qwen artifact.
pub struct QwenNeuralEngineVisionTower {
    sidecar: ValidatedQwenAneVisionSidecar,
    output_dtype: MlxDtype,
    astro_neural_engine_program_cache_directory: Option<PathBuf>,
    state: RefCell<LazyAneVisionState>,
}

impl fmt::Debug for QwenNeuralEngineVisionTower {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let loaded_bucket_count = self.loaded_bucket_count();
        formatter
            .debug_struct("QwenNeuralEngineVisionTower")
            .field("output_dtype", &self.output_dtype)
            .field("patch_buckets", &self.sidecar.manifest.patch_buckets)
            .field("weight_encoding", &self.sidecar.manifest.weight_encoding)
            .field("loaded_bucket_count", &loaded_bucket_count)
            .finish()
    }
}

impl Drop for QwenNeuralEngineVisionTower {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.try_borrow_mut() {
            state.runner = None;
            if let Some(ephemeral_dir) = state.ephemeral_compile_directory.take() {
                let _ = fs::remove_dir_all(ephemeral_dir);
            }
        }
    }
}

impl QwenNeuralEngineVisionTower {
    /// Creates a lazy ANE vision tower handle. No Core ML compilation or
    /// bucket loading occurs until an image request actually needs visual rows.
    #[must_use]
    pub fn new(
        sidecar: ValidatedQwenAneVisionSidecar,
        astro_neural_engine_program_cache_directory: Option<PathBuf>,
        output_dtype: MlxDtype,
    ) -> Self {
        Self {
            sidecar,
            output_dtype,
            astro_neural_engine_program_cache_directory,
            state: RefCell::new(LazyAneVisionState {
                compiled_model_path: None,
                runner: None,
                ephemeral_compile_directory: None,
                telemetry: AneVisionTelemetryCounters::default(),
            }),
        }
    }

    pub fn set_astro_neural_engine_program_cache_directory(
        &mut self,
        astro_neural_engine_program_cache_directory: Option<PathBuf>,
    ) {
        self.astro_neural_engine_program_cache_directory =
            astro_neural_engine_program_cache_directory;
    }

    #[must_use]
    pub fn loaded_bucket_count(&self) -> usize {
        self.state
            .borrow()
            .runner
            .as_ref()
            .map_or(0, VisionEncoderRunner::loaded_bucket_count)
    }

    #[must_use]
    pub fn vision_tower_shape(&self) -> VisionTowerShape {
        let manifest = &self.sidecar.manifest;
        VisionTowerShape::new(
            manifest.patch_input_channels(),
            manifest.hidden_channels,
            manifest.head_count,
            manifest.padded_intermediate_channels,
            manifest.spatial_merge_size,
            manifest.output_channels,
            manifest.layer_norm_epsilon,
        )
    }

    /// Builds a wire-ready status snapshot combining static manifest facts and
    /// live session telemetry from `state`.
    fn build_status_from_state(
        &self,
        state: &LazyAneVisionState,
        execution_state: NeuralEngineVisionState,
        active_bucket_patches: Option<u32>,
    ) -> NeuralEngineVisionStatus {
        let manifest = &self.sidecar.manifest;
        let loaded_bucket_count = state
            .runner
            .as_ref()
            .map_or(0, VisionEncoderRunner::loaded_bucket_count);
        NeuralEngineVisionStatus {
            layer_count: u32::try_from(manifest.depth).unwrap_or(u32::MAX),
            weight_encoding: ane_vision_weight_encoding_label(manifest.weight_encoding).to_owned(),
            patch_buckets: manifest
                .patch_buckets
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

    /// Current settled (`ready`) Apple Neural Engine vision status snapshot.
    #[must_use]
    pub fn current_status(&self) -> NeuralEngineVisionStatus {
        let state = self.state.borrow();
        self.build_status_from_state(&state, NeuralEngineVisionState::Ready, None)
    }

    /// Encodes one preprocessed image purely on `CpuAndNeuralEngine`, returning
    /// `(row_major_fp16_bits, merged_token_count, output_channels)` with zero
    /// `MlxRuntime` borrows so callers can also overlap ANE encoding on a
    /// background thread while MLX GPU prefills earlier prompt spans.
    pub fn encode_image_to_fp16_bits(
        &self,
        processed_image: &ProcessedImage,
    ) -> Result<(Vec<u16>, usize, usize), TextExecutionError> {
        self.encode_image_to_fp16_bits_with_progress(processed_image, None)
    }

    fn encode_image_to_fp16_bits_with_progress(
        &self,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<(Vec<u16>, usize, usize), TextExecutionError> {
        let grid_height = processed_image.image_grid.height_patch_count as usize;
        let grid_width = processed_image.image_grid.width_patch_count as usize;
        let actual_patches =
            grid_height
                .checked_mul(grid_width)
                .ok_or(TextExecutionError::InvalidInput {
                    description: "image patch grid dimensions overflowed",
                })?;
        let selected_bucket = self.select_bucket_for_patches(actual_patches)?;
        let selected_bucket_u32 = u32::try_from(selected_bucket).unwrap_or(u32::MAX);

        let mut state = self.state.borrow_mut();
        let (was_cold_bucket_load, bucket_load_ms) = self.prepare_runner_and_bucket(
            &mut state,
            selected_bucket,
            selected_bucket_u32,
            progress_reporter,
        )?;
        self.emit_progress_status(
            progress_reporter,
            &state,
            NeuralEngineVisionState::Encoding,
            Some(selected_bucket_u32),
        );
        // Live serving runs directly on `CpuAndNeuralEngine` without `MLComputePlan`
        // on the hot path; `verify_bucket_placement` asserts `off_ane == 0`.
        let encode_started_at = Instant::now();
        let runner = state
            .runner
            .as_mut()
            .expect("ANE vision runner initialized above");
        let row_major_fp16 = runner
            .encode_image_patches(&processed_image.pixel_values, grid_height, grid_width)
            .map_err(|error| {
                self.emit_progress_status(
                    progress_reporter,
                    &state,
                    NeuralEngineVisionState::Ready,
                    None,
                );
                TextExecutionError::TextModelForward {
                    description: format!("qwen ANE vision encode failed: {error}"),
                }
            })?;
        let encode_elapsed_ms =
            u64::try_from(encode_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let merge_area =
            self.sidecar.manifest.spatial_merge_size * self.sidecar.manifest.spatial_merge_size;
        let merged_tokens = actual_patches / merge_area;
        tracing::info!(
            bucket_patches = selected_bucket,
            actual_patches,
            merged_tokens,
            was_cold_bucket_load,
            bucket_load_ms,
            predict_ms = encode_elapsed_ms,
            "encoded image on Apple Neural Engine vision tower"
        );
        record_ane_vision_encode(
            &mut state.telemetry,
            selected_bucket_u32,
            merged_tokens,
            encode_elapsed_ms,
        );
        self.emit_progress_status(
            progress_reporter,
            &state,
            NeuralEngineVisionState::Ready,
            None,
        );
        Ok((
            row_major_fp16,
            merged_tokens,
            self.sidecar.manifest.output_channels,
        ))
    }

    fn prepare_runner_and_bucket(
        &self,
        state: &mut LazyAneVisionState,
        selected_bucket: usize,
        selected_bucket_u32: u32,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<(bool, u64), TextExecutionError> {
        let needs_bucket_load = self.needs_cold_compile(state)
            || state
                .runner
                .as_ref()
                .is_none_or(|runner| !runner.is_bucket_loaded(selected_bucket));
        if needs_bucket_load {
            // Keep `Compiling` active across `.mlpackage -> .mlmodelc` and
            // unloaded bucket `MLModel.load_function` so status surfaces never
            // appear frozen at `Encoding 0%` while Apple `aned` compiles (#3679).
            self.emit_progress_status(
                progress_reporter,
                state,
                NeuralEngineVisionState::Compiling,
                Some(selected_bucket_u32),
            );
        }
        let load_started_at = Instant::now();
        if let Err(open_error) = self.ensure_runner_opened(state) {
            self.emit_progress_status(
                progress_reporter,
                state,
                NeuralEngineVisionState::Ready,
                None,
            );
            return Err(open_error);
        }
        let runner = state
            .runner
            .as_mut()
            .expect("ANE vision runner initialized above");
        let was_cold_bucket_load = runner.load_bucket(selected_bucket).map_err(|error| {
            self.emit_progress_status(
                progress_reporter,
                state,
                NeuralEngineVisionState::Ready,
                None,
            );
            TextExecutionError::TextModelForward {
                description: format!(
                    "qwen ANE vision bucket {selected_bucket} load failed: {error}"
                ),
            }
        })?;
        let bucket_load_ms =
            u64::try_from(load_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok((was_cold_bucket_load, bucket_load_ms))
    }

    fn emit_progress_status(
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

    fn needs_cold_compile(&self, state: &LazyAneVisionState) -> bool {
        if state.runner.is_some()
            || state
                .compiled_model_path
                .as_ref()
                .is_some_and(|path| path.is_dir())
            || self.sidecar.bundled_compiled_model_path().is_some()
        {
            return false;
        }
        let Some(program_cache_directory) =
            self.astro_neural_engine_program_cache_directory.as_deref()
        else {
            return true;
        };
        !sidecar_program_cache_entry_directory(
            program_cache_directory,
            ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX,
            &self.sidecar.manifest_sha256,
        )
        .join("vision_tower.mlmodelc")
        .is_dir()
    }

    /// Runs Core ML `MLComputePlan` for `bucket_patches` and returns the count
    /// of operations placed off the Apple Neural Engine (expected `0`).
    pub fn verify_bucket_placement(
        &self,
        bucket_patches: usize,
    ) -> Result<usize, TextExecutionError> {
        let mut state = self.state.borrow_mut();
        self.ensure_runner_opened(&mut state)?;
        let runner = state
            .runner
            .as_mut()
            .expect("ANE vision runner initialized above");
        runner
            .operations_off_neural_engine_for_bucket(bucket_patches)
            .map_err(|error| TextExecutionError::TextModelForward {
                description: format!("qwen ANE vision placement verification failed: {error}"),
            })
    }

    fn select_bucket_for_patches(
        &self,
        actual_patches: usize,
    ) -> Result<usize, TextExecutionError> {
        for &bucket in &self.sidecar.manifest.patch_buckets {
            if bucket >= actual_patches {
                return Ok(bucket);
            }
        }
        Err(TextExecutionError::TextModelForward {
            description: format!(
                "image requires {actual_patches} patches which exceeds maximum ANE vision bucket {}",
                self.sidecar.manifest.max_patch_count()
            ),
        })
    }

    fn ensure_runner_opened(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Result<(), TextExecutionError> {
        if state.runner.is_some() {
            return Ok(());
        }
        let compiled_path = self.ensure_compiled_model_path(state)?;
        let runner = VisionEncoderRunner::open(
            compiled_path,
            &self.sidecar.pos_embed_path(),
            self.vision_tower_shape(),
            self.sidecar.manifest.patch_buckets.clone(),
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .map_err(|error| TextExecutionError::TextModelForward {
            description: format!("failed to open Qwen ANE vision runner: {error}"),
        })?;
        state.runner = Some(runner);
        Ok(())
    }

    fn ensure_compiled_model_path(
        &self,
        state: &mut LazyAneVisionState,
    ) -> Result<PathBuf, TextExecutionError> {
        if let Some(existing_path) = state.compiled_model_path.as_ref()
            && existing_path.is_dir()
        {
            return Ok(existing_path.clone());
        }
        if let Some(bundled_compiled) = self.sidecar.bundled_compiled_model_path() {
            state.compiled_model_path = Some(bundled_compiled.clone());
            return Ok(bundled_compiled);
        }
        let portable_package = self.sidecar.portable_package_path();
        let target_compiled_path = resolve_compiled_vision_program_cache_path(
            self.astro_neural_engine_program_cache_directory.as_deref(),
            &self.sidecar.manifest_sha256,
            state,
        )?;
        if !target_compiled_path.is_dir() {
            if let Some(parent_directory) = target_compiled_path.parent() {
                fs::create_dir_all(parent_directory).map_err(|error| {
                    TextExecutionError::TextModelForward {
                        description: format!(
                            "failed to prepare astro_neural_engine_program_cache directory for ANE vision: {error}"
                        ),
                    }
                })?;
            }
            tracing::info!(
                package = %portable_package.display(),
                target = %target_compiled_path.display(),
                "compiling portable Qwen ANE vision package into astro_neural_engine_program_cache"
            );
            compile_model_to(&portable_package, &target_compiled_path).map_err(|error| {
                TextExecutionError::TextModelForward {
                    description: format!(
                        "failed to compile portable Qwen ANE vision package: {error}"
                    ),
                }
            })?;
        }
        state.compiled_model_path = Some(target_compiled_path.clone());
        Ok(target_compiled_path)
    }
}

impl Qwen3_5VisionEncoder for QwenNeuralEngineVisionTower {
    fn encode_single_image(
        &self,
        runtime: &MlxRuntime,
        _compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
        processed_image: &ProcessedImage,
        progress_reporter: Option<&LoadProgressReporter>,
    ) -> Result<MlxArray, TextExecutionError> {
        let (row_major_fp16, merged_tokens, output_channels) =
            self.encode_image_to_fp16_bits_with_progress(processed_image, progress_reporter)?;
        let merged_tokens_i32 =
            i32::try_from(merged_tokens).map_err(|_| TextExecutionError::InvalidInput {
                description: "merged visual token count exceeds MLX dimension range",
            })?;
        let output_channels_i32 =
            i32::try_from(output_channels).map_err(|_| TextExecutionError::InvalidInput {
                description: "visual output channel count exceeds MLX dimension range",
            })?;
        let raw_fp16_bytes = fp16_bits_as_little_endian_bytes(&row_major_fp16);
        let fp16_embeddings = array_from_raw_bytes(
            &raw_fp16_bytes,
            &[merged_tokens_i32, output_channels_i32],
            MlxDtype::Float16,
        )?;
        if self.output_dtype == MlxDtype::Float16 {
            return Ok(fp16_embeddings);
        }
        // Single-pass `astype` allocates an owned buffer in the text model's
        // embedding dtype (`BFloat16`) without any redundant follow-up copy.
        Ok(runtime.astype(&fp16_embeddings, self.output_dtype)?)
    }

    fn neural_engine_vision_status(&self) -> Option<NeuralEngineVisionStatus> {
        Some(self.current_status())
    }

    /// ANE vision buckets run inside Core ML (`CpuAndNeuralEngine`) with zero
    /// MLX GPU allocations; returning `0` keeps `MlxActiveMemoryBreakdown`
    /// accurate while up to 2 buckets stay warm across multi-turn image sessions.
    fn resident_payload_bytes(&self) -> u64 {
        0
    }

    fn tower_payload_bytes(&self) -> u64 {
        self.sidecar.sidecar_payload_bytes
    }

    fn release_used_weights(&mut self, _runtime: &MlxRuntime) -> Result<bool, TextExecutionError> {
        let released = self
            .state
            .borrow_mut()
            .runner
            .as_mut()
            .map_or(0, VisionEncoderRunner::release_loaded_buckets);
        Ok(released > 0)
    }
}

/// Resolves a content-addressed directory inside `astro_neural_engine_program_cache`
/// for a pre-baked ANE sidecar (`vision_tower` or `mixer_out`).
///
/// When `astro_neural_engine_program_cache_directory` uses the standard
/// `<neural-engine-programs>/<model_id>/<revision>-<weights_fingerprint>` layout,
/// sidecars live under `<neural-engine-programs>/<model_id>/sidecars/<prefix>-<sha>-<host>`
/// so updating an unrelated sidecar or base model shard never changes an unchanged
/// `.mlmodelc`'s path or busts macOS `aned`'s path-keyed E5 binary cache (#3679).
pub(super) fn sidecar_program_cache_entry_directory(
    astro_neural_engine_program_cache_directory: &Path,
    subdirectory_prefix: &str,
    manifest_sha256: &str,
) -> PathBuf {
    let short_digest = manifest_sha256.get(..16).unwrap_or(manifest_sha256);
    let host_suffix = sanitize_host_key(current_host_environment().unwrap_or("unknown-host"));
    let entry_name = format!("{subdirectory_prefix}-{short_digest}-{host_suffix}");
    let base_directory = if let Some(model_directory) =
        astro_neural_engine_program_cache_directory.parent()
        && model_directory
            .parent()
            .and_then(Path::file_name)
            .and_then(std::ffi::OsStr::to_str)
            == Some(NEURAL_ENGINE_PROGRAM_ROOT_DIRECTORY_NAME)
    {
        model_directory.join(ANE_SIDECAR_PROGRAM_SUBDIRECTORY_NAME)
    } else {
        astro_neural_engine_program_cache_directory.to_path_buf()
    };
    base_directory.join(entry_name)
}

fn resolve_compiled_vision_program_cache_path(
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

pub(super) fn sanitize_host_key(raw_host: &str) -> String {
    raw_host
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

fn ane_vision_weight_encoding_label(encoding: QwenAneVisionWeightEncoding) -> &'static str {
    match encoding {
        QwenAneVisionWeightEncoding::Fp16 => "fp16",
        QwenAneVisionWeightEncoding::DynW8 => "dyn_w8",
    }
}

fn record_ane_vision_encode(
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

#[cfg(test)]
#[path = "neural_engine_vision_tower_tests.rs"]
mod tests;
