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

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use neural_engine::core_ml::{CoreMlComputeUnits, compile_model_to};
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::documents::vision_tower::VisionTowerShape;
use neural_engine_runtime::host_description::current_host_environment;
use runtime_integration::{MlxRuntime, array_from_raw_bytes};
use text_generation::execution_error::TextExecutionError;

use crate::artifacts::ValidatedQwenAneVisionSidecar;
use crate::vision::{ProcessedImage, Qwen3_5VisionEncoder, Qwen3_5VisionModel};

const ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX: &str = "qwen-ane-vision";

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

struct LazyAneVisionState {
    compiled_model_path: Option<PathBuf>,
    runner: Option<VisionEncoderRunner>,
    /// Temporary compile directory held alive only when no persistent
    /// `astro_neural_engine_program_cache` directory was configured.
    ephemeral_compile_directory: Option<PathBuf>,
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

    /// Encodes one preprocessed image purely on `CpuAndNeuralEngine`, returning
    /// `(row_major_fp16_bits, merged_token_count, output_channels)` with zero
    /// `MlxRuntime` borrows so callers can also overlap ANE encoding on a
    /// background thread while MLX GPU prefills earlier prompt spans.
    pub fn encode_image_to_fp16_bits(
        &self,
        processed_image: &ProcessedImage,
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
        let _ = selected_bucket;

        let mut state = self.state.borrow_mut();
        self.ensure_runner_opened(&mut state)?;
        // Live serving executes directly on `CoreMlComputeUnits::CpuAndNeuralEngine`
        // (matching `bonsai-ane`) instead of invoking `MLComputePlan` on the
        // request critical path, which otherwise runs a second full Core ML
        // compile pass (~2x cold latency). Call `verify_bucket_placement` in
        // packaging checks and hardware tests to assert `off_ane == 0`.
        let runner = state
            .runner
            .as_mut()
            .expect("ANE vision runner initialized above");
        let row_major_fp16 = runner
            .encode_image_patches(&processed_image.pixel_values, grid_height, grid_width)
            .map_err(|error| TextExecutionError::TextModelForward {
                description: format!("qwen ANE vision encode failed: {error}"),
            })?;
        let merge_area =
            self.sidecar.manifest.spatial_merge_size * self.sidecar.manifest.spatial_merge_size;
        let merged_tokens = actual_patches / merge_area;
        Ok((
            row_major_fp16,
            merged_tokens,
            self.sidecar.manifest.output_channels,
        ))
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
    ) -> Result<MlxArray, TextExecutionError> {
        let (row_major_fp16, merged_tokens, output_channels) =
            self.encode_image_to_fp16_bits(processed_image)?;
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

    fn resident_payload_bytes(&self) -> u64 {
        if self.loaded_bucket_count() > 0 {
            self.sidecar.sidecar_payload_bytes
        } else {
            0
        }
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

fn program_cache_entry_directory(
    astro_neural_engine_program_cache_root: &Path,
    manifest_sha256: &str,
) -> PathBuf {
    let short_digest = manifest_sha256.get(..16).unwrap_or(manifest_sha256);
    let host_suffix = sanitize_host_key(current_host_environment().unwrap_or("unknown-host"));
    astro_neural_engine_program_cache_root.join(format!(
        "{ANE_VISION_PROGRAM_CACHE_SUBDIRECTORY_PREFIX}-{short_digest}-{host_suffix}"
    ))
}

fn resolve_compiled_vision_program_cache_path(
    astro_neural_engine_program_cache_directory: Option<&Path>,
    manifest_sha256: &str,
    state: &mut LazyAneVisionState,
) -> Result<PathBuf, TextExecutionError> {
    if let Some(astro_neural_engine_program_cache_root) =
        astro_neural_engine_program_cache_directory
    {
        return Ok(program_cache_entry_directory(
            astro_neural_engine_program_cache_root,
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

fn sanitize_host_key(raw_host: &str) -> String {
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
