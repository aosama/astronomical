//! Optional Apple Neural Engine vision encoder sidecar for `inkling2`
//! (`astronomical-ane-vision.json` + `vision_tower.mlpackage` + `vision_pos_embed.bin`).
//!
//! Keeps Core ML compilation, `astro_neural_engine_program_cache` caching, and
//! pure-ANE (`CpuAndNeuralEngine`, `off_ane == 0`) execution separate from the
//! MLX GPU fallback tower. Images fitting within the largest compiled ANE patch
//! bucket (`<= 4,096` sub-patches) run entirely on the Neural Engine with zero
//! MLX GPU vision memory; oversized images fall back transparently to GPU.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use artifact_validation::qwen_ane_manifests::{
    QwenAneVisionManifest, ValidatedQwenAneVisionSidecar,
};
use ipc_protocol::NeuralEngineVisionStatus;
use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::core_ml::{CoreMlComputeUnits, compile_model_to};
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::documents::vision_tower::{VisionTowerShape, VisionTowerVariant};
use runtime_integration::{MlxRuntime, MlxRuntimeError, array_from_raw_bytes};
use text_generation::ProcessedImage;

use crate::network::forward_error;

const ANE_VISION_CACHE_SUBDIR: &str = "inkling2-ane-vision";

pub(super) struct InklingAnePictureTower {
    sidecar: ValidatedQwenAneVisionSidecar,
    output_dtype: MlxDtype,
    runner: Option<VisionEncoderRunner>,
    ephemeral_compile_directory: Option<PathBuf>,
    images_encoded_count: u64,
    visual_tokens_encoded_count: u64,
    total_encode_ms: u64,
    last_encode_ms: Option<u64>,
    last_bucket_patches: Option<u32>,
    last_visual_token_count: Option<u32>,
    last_emitted_status: Option<NeuralEngineVisionStatus>,
}

impl InklingAnePictureTower {
    /// Discovers and validates an optional `astronomical-ane-vision.json`
    /// sidecar inside `model_directory`. Returns `None` when absent or invalid.
    pub(super) fn discover(model_directory: &Path, output_dtype: MlxDtype) -> Option<Self> {
        match QwenAneVisionManifest::read_optional_from_directory(model_directory) {
            Ok(Some(sidecar)) => Some(Self {
                sidecar,
                output_dtype,
                runner: None,
                ephemeral_compile_directory: None,
                images_encoded_count: 0,
                visual_tokens_encoded_count: 0,
                total_encode_ms: 0,
                last_encode_ms: None,
                last_bucket_patches: None,
                last_visual_token_count: None,
                last_emitted_status: None,
            }),
            Ok(None) => None,
            Err(error) => {
                tracing::warn!(
                    %error,
                    model_directory = %model_directory.display(),
                    "ignoring invalid Inkling-2 ANE vision sidecar; falling back to GPU vision tower"
                );
                None
            }
        }
    }

    pub(super) fn max_patch_count(&self) -> usize {
        self.sidecar.manifest.max_patch_count()
    }

    pub(super) fn can_encode(&self, processed_image: &ProcessedImage) -> bool {
        let sub_patches = processed_image.pixel_values_row_count;
        sub_patches > 0
            && sub_patches <= self.max_patch_count()
            && processed_image.pixel_values_column_count
                == self.sidecar.manifest.patch_input_channels()
    }

    /// Snapshot of this sidecar's capabilities and live counters for
    /// Observatory and worker status reporting.
    pub(super) fn neural_engine_vision_status(&self) -> NeuralEngineVisionStatus {
        let manifest = &self.sidecar.manifest;
        let loaded_bucket_count = self
            .runner
            .as_ref()
            .map_or(0, VisionEncoderRunner::loaded_bucket_count);
        let mut status = NeuralEngineVisionStatus::ready(
            u32::try_from(manifest.depth).unwrap_or(u32::MAX),
            manifest.weight_encoding.as_label(),
            manifest
                .patch_buckets
                .iter()
                .map(|&bucket| u32::try_from(bucket).unwrap_or(u32::MAX))
                .collect(),
            self.sidecar.sidecar_payload_bytes,
        );
        status.loaded_bucket_count = u32::try_from(loaded_bucket_count).unwrap_or(u32::MAX);
        status.images_encoded_count = self.images_encoded_count;
        status.visual_tokens_encoded_count = self.visual_tokens_encoded_count;
        status.total_encode_ms = self.total_encode_ms;
        status.last_encode_ms = self.last_encode_ms;
        status.last_bucket_patches = self.last_bucket_patches;
        status.last_visual_token_count = self.last_visual_token_count;
        status
    }

    /// Returns a fresh [`NeuralEngineVisionStatus`] only when counters or
    /// loaded bucket state changed since the previous emission.
    pub(super) fn poll_changed_status(&mut self) -> Option<NeuralEngineVisionStatus> {
        let current = self.neural_engine_vision_status();
        if self.last_emitted_status.as_ref() == Some(&current) {
            return None;
        }
        self.last_emitted_status = Some(current.clone());
        Some(current)
    }

    /// Encodes one preprocessed Inkling-2 image on the Apple Neural Engine and
    /// returns `[regions, text_hidden]` in the language model's compact dtype.
    pub(super) fn encode_image(
        &mut self,
        runtime: &MlxRuntime,
        processed_image: &ProcessedImage,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let merge_size = self.sidecar.manifest.spatial_merge_size;
        let grid_height = usize::try_from(processed_image.image_grid.height_patch_count)
            .map_err(|_| forward_error("Inkling-2 image grid height overflows usize"))?
            * merge_size;
        let grid_width = usize::try_from(processed_image.image_grid.width_patch_count)
            .map_err(|_| forward_error("Inkling-2 image grid width overflows usize"))?
            * merge_size;
        let actual_patches = grid_height * grid_width;
        let selected_bucket = self
            .sidecar
            .manifest
            .patch_buckets
            .iter()
            .copied()
            .find(|&bucket| bucket >= actual_patches)
            .unwrap_or(actual_patches);
        let expected_regions = processed_image.image_token_count_after_spatial_merge;
        let output_channels = self.sidecar.manifest.output_channels;
        let output_dtype = self.output_dtype;

        let started_at = Instant::now();
        let runner = self.ensure_runner()?;
        let row_major_fp16 = runner
            .encode_image_patches(&processed_image.pixel_values, grid_height, grid_width)
            .map_err(|error| {
                forward_error(&format!("Inkling-2 ANE vision encode failed: {error}"))
            })?;
        let encode_elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

        self.images_encoded_count = self.images_encoded_count.saturating_add(1);
        self.visual_tokens_encoded_count = self
            .visual_tokens_encoded_count
            .saturating_add(u64::try_from(expected_regions).unwrap_or(u64::MAX));
        self.total_encode_ms = self.total_encode_ms.saturating_add(encode_elapsed_ms);
        self.last_encode_ms = Some(encode_elapsed_ms);
        self.last_bucket_patches = Some(u32::try_from(selected_bucket).unwrap_or(u32::MAX));
        self.last_visual_token_count = Some(u32::try_from(expected_regions).unwrap_or(u32::MAX));

        tracing::info!(
            bucket_patches = selected_bucket,
            actual_patches,
            merged_tokens = expected_regions,
            encode_elapsed_ms,
            "encoded Inkling-2 image on Apple Neural Engine vision tower"
        );

        let raw_bytes: Vec<u8> = row_major_fp16
            .iter()
            .flat_map(|half_bits| half_bits.to_le_bytes())
            .collect();
        let fp16_array = array_from_raw_bytes(
            &raw_bytes,
            &[
                i32::try_from(expected_regions).unwrap_or(i32::MAX),
                i32::try_from(output_channels).unwrap_or(i32::MAX),
            ],
            MlxDtype::Float16,
        )?;
        if output_dtype == MlxDtype::Float16 {
            Ok(fp16_array)
        } else {
            Ok(runtime.astype(&fp16_array, output_dtype)?)
        }
    }

    /// Releases loaded Core ML bucket handles so idle sessions hold zero
    /// wired ANE vision surfaces.
    pub(super) fn release_loaded_buckets(&mut self) {
        if let Some(runner) = self.runner.as_mut() {
            let _ = runner.release_loaded_buckets();
        }
    }

    fn ensure_runner(&mut self) -> Result<&mut VisionEncoderRunner, MlxRuntimeError> {
        if self.runner.is_none() {
            let compiled_path = self.resolve_compiled_model_path()?;
            let sidecar_manifest = &self.sidecar.manifest;
            let shape = VisionTowerShape::with_variant(
                sidecar_manifest.patch_input_channels(),
                sidecar_manifest.hidden_channels,
                sidecar_manifest.head_count,
                sidecar_manifest.padded_intermediate_channels,
                sidecar_manifest.spatial_merge_size,
                sidecar_manifest.output_channels,
                sidecar_manifest.layer_norm_epsilon,
                VisionTowerVariant::Inkling2,
            );
            let runner = VisionEncoderRunner::open(
                compiled_path,
                &self.sidecar.pos_embed_path(),
                shape,
                sidecar_manifest.patch_buckets.clone(),
                CoreMlComputeUnits::CpuAndNeuralEngine,
            )
            .map_err(|error| {
                forward_error(&format!(
                    "failed to open Inkling-2 ANE vision runner: {error}"
                ))
            })?;
            self.runner = Some(runner);
        }
        Ok(self.runner.as_mut().expect("runner initialized above"))
    }

    fn resolve_compiled_model_path(&mut self) -> Result<PathBuf, MlxRuntimeError> {
        if let Some(bundled) = self.sidecar.bundled_compiled_model_path() {
            return Ok(bundled);
        }
        let cache_root = persistent_ane_vision_cache_dir(&self.sidecar.manifest.content_sha256);
        let cached_compiled = cache_root.join("vision_tower.mlmodelc");
        if cached_compiled.is_dir() {
            return Ok(cached_compiled);
        }
        let portable_package = self.sidecar.portable_package_path();
        if fs::create_dir_all(&cache_root).is_ok() {
            let staging_path = cache_root.join(format!(
                "vision_tower.staging-{}.mlmodelc",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&staging_path);
            compile_model_to(&portable_package, &staging_path).map_err(|error| {
                forward_error(&format!(
                    "failed to compile Inkling-2 ANE vision package: {error}"
                ))
            })?;
            if fs::rename(&staging_path, &cached_compiled).is_ok() {
                return Ok(cached_compiled);
            }
            if cached_compiled.is_dir() {
                let _ = fs::remove_dir_all(&staging_path);
                return Ok(cached_compiled);
            }
            self.ephemeral_compile_directory = Some(staging_path.clone());
            return Ok(staging_path);
        }
        let ephemeral_root = std::env::temp_dir().join(format!(
            "{ANE_VISION_CACHE_SUBDIR}-ephemeral-{}",
            std::process::id()
        ));
        let ephemeral_compiled = ephemeral_root.join("vision_tower.mlmodelc");
        compile_model_to(&portable_package, &ephemeral_compiled).map_err(|error| {
            forward_error(&format!(
                "failed to compile Inkling-2 ANE vision package: {error}"
            ))
        })?;
        self.ephemeral_compile_directory = Some(ephemeral_root);
        Ok(ephemeral_compiled)
    }
}

impl Drop for InklingAnePictureTower {
    fn drop(&mut self) {
        if let Some(temp_dir) = self.ephemeral_compile_directory.take() {
            let _ = fs::remove_dir_all(temp_dir);
        }
    }
}

fn persistent_ane_vision_cache_dir(content_sha256: &str) -> PathBuf {
    let short_digest = &content_sha256[..content_sha256.len().min(16)];
    let base = config::AstronomicalConfig::load_from_development_location()
        .ok()
        .map(|cfg| cfg.neural_engine_program_directory().to_path_buf())
        .unwrap_or_else(|| std::env::temp_dir().join("astronomical-ane-cache"));
    base.join(format!("{ANE_VISION_CACHE_SUBDIR}-{short_digest}"))
}

#[cfg(test)]
#[path = "ane_picture_tower_tests.rs"]
mod ane_picture_tower_tests;
