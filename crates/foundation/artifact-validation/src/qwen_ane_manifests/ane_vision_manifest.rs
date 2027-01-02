//! Manifest describing a pre-baked Apple Neural Engine Vision Transformer
//! sidecar (`astronomical-ane-vision.json`) inside a hybrid GPU + ANE Qwen3.5
//! or Qwen4 model folder (issue #3660).
//!
//! All file references inside the manifest are single-segment relative names
//! within the model folder so hybrid bundles stay portable across Apple Silicon
//! machines and contain no workstation paths.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::ane_sidecar_common::{
    directory_payload_bytes, has_sidecar_bundle_directory, is_single_segment_relative_name,
    read_optional_sidecar_manifest_bytes, resolve_sidecar_bundle_path, revision_with_sidecar_tag,
};

/// File name of the Qwen ANE vision sidecar manifest inside a hybrid model directory.
pub const QWEN_ANE_VISION_MANIFEST_FILE_NAME: &str = "astronomical-ane-vision.json";

/// Current schema version for `astronomical-ane-vision.json`.
pub const QWEN_ANE_VISION_FORMAT_VERSION: u32 = 1;

/// Default multifunction patch buckets for Qwen4 document/screenshot vision.
pub const DEFAULT_QWEN_ANE_VISION_PATCH_BUCKETS: [usize; 5] = [256, 576, 1_024, 2_304, 4_096];

/// Weight encoding baked into `vision_tower.mlpackage` / `vision_tower.mlmodelc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenAneVisionWeightEncoding {
    /// Lossless dense FP16 (`0.83 GB` for 27-block Qwen4 ViT; universal M1-M6).
    Fp16,
    /// CoreML8 `DynW8` (`W8A8` per-channel signed INT8 weights with dynamic
    /// per-patch activation rescaling, `0.42 GB` for 27-block Qwen4 ViT; M2+).
    DynW8,
    /// Mixed precision (#3690): `DenseFp16` attention/merger + `DynamicW8A8` MLP.
    Fp16AttnDynW8Mlp,
    /// Output-channel-grouped 4-bit Lloyd-Max LUT palettization (`~215 MiB` for
    /// 27-block Qwen4 ViT; fits under 256 MiB for 5-bucket `aned` caching; M1-M6).
    Lut4,
    /// Mixed precision (#3690): `DenseFp16` attention/merger + 4-bit LUT MLP.
    Fp16AttnLut4Mlp,
}

impl QwenAneVisionWeightEncoding {
    /// Stable snake_case label reported in diagnostics and Observatory telemetry.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::DynW8 => "dyn_w8",
            Self::Fp16AttnDynW8Mlp => "fp16_attn_dyn_w8_mlp",
            Self::Lut4 => "lut4",
            Self::Fp16AttnLut4Mlp => "fp16_attn_lut4_mlp",
        }
    }
}

/// Self-attention tiling strategy baked into the multifunction vision program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenAneVisionAttentionTiling {
    /// Untiled up to `P = 1,024`, then adaptive SRAM-bounded query tiling.
    AdaptiveSram,
    /// Fixed query-tile width for buckets above `1,024`.
    QueryTiled,
    /// Per-head 4D channel-major attention (`ml-ane-transformers` layout).
    SplitHead4d,
    /// Untiled `[1, H, P, P]` attention for every bucket.
    Untiled,
    /// Per-head `BC1S` channel-axis `softmax(axis = 1)` with contiguous-`D`
    /// query tiling (`tile = 2,048`, `1.42×` at `2,304p`, `1.50×` at `4,096p`, `#3799`).
    SplitHead4dQueryTiled,
}

/// Serialized manifest written beside a hybrid Qwen3.5 / Qwen4 model's
/// pre-baked ANE vision tower (`astronomical-ane-vision.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QwenAneVisionManifest {
    pub format_version: u32,
    pub source_revision: String,
    /// Portable Core ML `.mlpackage` directory (single-segment relative name).
    pub vision_package_file: String,
    /// Optional host-compiled `.mlmodelc` directory (single-segment relative name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_vision_tower_file: Option<String>,
    /// Pre-extracted fp16 learned position embedding table (`vision_pos_embed.bin`).
    pub pos_embed_file: String,
    pub depth: usize,
    pub hidden_channels: usize,
    pub head_count: usize,
    pub logical_intermediate_channels: usize,
    pub padded_intermediate_channels: usize,
    pub output_channels: usize,
    pub layer_norm_epsilon: f32,
    pub position_embedding_grid_side: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    pub patch_buckets: Vec<usize>,
    pub weight_encoding: QwenAneVisionWeightEncoding,
    pub attention_tiling: QwenAneVisionAttentionTiling,
    pub contraction_part_width: usize,
    pub content_sha256: String,
}

/// Validated on-disk ANE vision sidecar bundle discovered inside a hybrid model directory.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedQwenAneVisionSidecar {
    pub manifest: QwenAneVisionManifest,
    pub manifest_sha256: String,
    pub sidecar_payload_bytes: u64,
    pub model_directory: PathBuf,
}

impl ValidatedQwenAneVisionSidecar {
    /// Returns the host-compiled `.mlmodelc` path if shipped directly in the
    /// hybrid folder and present on disk.
    #[must_use]
    pub fn bundled_compiled_model_path(&self) -> Option<PathBuf> {
        let compiled_name = self.manifest.compiled_vision_tower_file.as_deref()?;
        let compiled_path = self.model_directory.join(compiled_name);
        compiled_path.is_dir().then_some(compiled_path)
    }

    /// Returns the portable `.mlpackage` path inside the hybrid folder.
    #[must_use]
    pub fn portable_package_path(&self) -> PathBuf {
        self.model_directory
            .join(&self.manifest.vision_package_file)
    }

    /// Returns the pre-extracted fp16 position table path inside the hybrid folder.
    #[must_use]
    pub fn pos_embed_path(&self) -> PathBuf {
        self.model_directory.join(&self.manifest.pos_embed_file)
    }
}

/// Why `astronomical-ane-vision.json` or its referenced files failed validation.
#[derive(Debug, Error)]
pub enum QwenAneVisionManifestError {
    #[error("failed to read {QWEN_ANE_VISION_MANIFEST_FILE_NAME}: {source}")]
    ReadManifest { source: std::io::Error },
    #[error("failed to parse {QWEN_ANE_VISION_MANIFEST_FILE_NAME}: {source}")]
    ParseManifest { source: serde_json::Error },
    #[error("unsupported ANE vision manifest format_version {version}")]
    UnsupportedFormatVersion { version: u32 },
    #[error("invalid ANE vision manifest field '{field}': {reason}")]
    InvalidField {
        field: &'static str,
        reason: &'static str,
    },
    #[error("missing ANE vision sidecar artifact '{file_name}'")]
    MissingArtifact { file_name: String },
    #[error("failed to measure ANE vision sidecar payload bytes: {source}")]
    MeasurePayload { source: std::io::Error },
}

impl QwenAneVisionManifest {
    /// Reads and validates `astronomical-ane-vision.json` if present in `model_directory`.
    /// Returns `Ok(None)` when no ANE vision manifest file exists.
    pub fn read_optional_from_directory(
        model_directory: &Path,
    ) -> Result<Option<ValidatedQwenAneVisionSidecar>, QwenAneVisionManifestError> {
        let Some((manifest_bytes, manifest_sha256)) = read_optional_sidecar_manifest_bytes(
            model_directory,
            QWEN_ANE_VISION_MANIFEST_FILE_NAME,
        )
        .map_err(|source| QwenAneVisionManifestError::ReadManifest { source })?
        else {
            return Ok(None);
        };
        let manifest: Self = serde_json::from_slice(&manifest_bytes)
            .map_err(|source| QwenAneVisionManifestError::ParseManifest { source })?;
        manifest.validate_for_directory(model_directory)?;
        let sidecar_payload_bytes = manifest.measure_payload_bytes(model_directory)?;
        Ok(Some(ValidatedQwenAneVisionSidecar {
            manifest,
            manifest_sha256,
            sidecar_payload_bytes,
            model_directory: model_directory.to_path_buf(),
        }))
    }

    /// Number of flattened patch input channels (`in_channels * temporal * patch_size^2`).
    #[must_use]
    pub const fn patch_input_channels(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Largest compiled patch bucket supported by this sidecar.
    #[must_use]
    pub fn max_patch_count(&self) -> usize {
        self.patch_buckets.iter().copied().max().unwrap_or(0)
    }

    /// Maximum pixel area (`max_patch_count * patch_size^2`) that fits inside
    /// the largest compiled ANE patch bucket.
    #[must_use]
    pub fn max_pixel_budget(&self) -> u64 {
        let max_patches = self.max_patch_count() as u64;
        let patch_area = (self.patch_size as u64).saturating_mul(self.patch_size as u64);
        max_patches.saturating_mul(patch_area)
    }

    /// Revision suffix mixed into the hybrid model's revision so
    /// `astro_ssd_prompt_cache` keys stay isolated from stock GPU checkpoints.
    #[must_use]
    pub fn revision_with_manifest_digest(base_revision: &str, manifest_sha256: &str) -> String {
        revision_with_sidecar_tag(base_revision, "anevis", manifest_sha256)
    }

    /// Validates schema invariants and verifies every referenced sidecar file exists.
    pub fn validate_for_directory(
        &self,
        model_directory: &Path,
    ) -> Result<(), QwenAneVisionManifestError> {
        if self.format_version != QWEN_ANE_VISION_FORMAT_VERSION {
            return Err(QwenAneVisionManifestError::UnsupportedFormatVersion {
                version: self.format_version,
            });
        }
        validate_single_segment_name("vision_package_file", &self.vision_package_file)?;
        if let Some(compiled) = self.compiled_vision_tower_file.as_deref() {
            validate_single_segment_name("compiled_vision_tower_file", compiled)?;
        }
        validate_single_segment_name("pos_embed_file", &self.pos_embed_file)?;
        self.validate_dimensions()?;
        self.validate_patch_buckets()?;
        self.validate_on_disk_files(model_directory)
    }

    fn validate_dimensions(&self) -> Result<(), QwenAneVisionManifestError> {
        let positive_fields = [
            ("patch_size", self.patch_size),
            ("temporal_patch_size", self.temporal_patch_size),
            ("spatial_merge_size", self.spatial_merge_size),
            ("in_channels", self.in_channels),
            ("hidden_channels", self.hidden_channels),
            ("head_count", self.head_count),
            (
                "logical_intermediate_channels",
                self.logical_intermediate_channels,
            ),
            (
                "padded_intermediate_channels",
                self.padded_intermediate_channels,
            ),
            ("depth", self.depth),
            ("output_channels", self.output_channels),
            (
                "position_embedding_grid_side",
                self.position_embedding_grid_side,
            ),
            ("contraction_part_width", self.contraction_part_width),
        ];
        for (field, value) in positive_fields {
            if value == 0 {
                return Err(QwenAneVisionManifestError::InvalidField {
                    field,
                    reason: "must be positive",
                });
            }
        }
        if !self.hidden_channels.is_multiple_of(self.head_count) {
            return Err(QwenAneVisionManifestError::InvalidField {
                field: "hidden_channels",
                reason: "must divide evenly by head_count",
            });
        }
        if !(self.hidden_channels / self.head_count).is_multiple_of(4) {
            return Err(QwenAneVisionManifestError::InvalidField {
                field: "head_count",
                reason: "head_dimension must be divisible by 4 for 2D vision RoPE",
            });
        }
        if self.padded_intermediate_channels < self.logical_intermediate_channels {
            return Err(QwenAneVisionManifestError::InvalidField {
                field: "padded_intermediate_channels",
                reason: "must be at least logical_intermediate_channels",
            });
        }
        if !self.layer_norm_epsilon.is_finite() || self.layer_norm_epsilon <= 0.0 {
            return Err(QwenAneVisionManifestError::InvalidField {
                field: "layer_norm_epsilon",
                reason: "must be finite and positive",
            });
        }
        if self.content_sha256.trim().is_empty() {
            return Err(QwenAneVisionManifestError::InvalidField {
                field: "content_sha256",
                reason: "must not be empty",
            });
        }
        Ok(())
    }

    fn validate_patch_buckets(&self) -> Result<(), QwenAneVisionManifestError> {
        if self.patch_buckets.is_empty() {
            return Err(QwenAneVisionManifestError::InvalidField {
                field: "patch_buckets",
                reason: "must declare at least one patch bucket",
            });
        }
        let merge_area = self.spatial_merge_size * self.spatial_merge_size;
        let mut previous = 0_usize;
        for &bucket in &self.patch_buckets {
            if bucket == 0 || !bucket.is_multiple_of(merge_area) {
                return Err(QwenAneVisionManifestError::InvalidField {
                    field: "patch_buckets",
                    reason: "every patch bucket must be positive and divisible by spatial_merge_size^2",
                });
            }
            if bucket <= previous {
                return Err(QwenAneVisionManifestError::InvalidField {
                    field: "patch_buckets",
                    reason: "patch buckets must be strictly ascending",
                });
            }
            previous = bucket;
        }
        Ok(())
    }

    fn validate_on_disk_files(
        &self,
        model_directory: &Path,
    ) -> Result<(), QwenAneVisionManifestError> {
        let pos_embed_path = model_directory.join(&self.pos_embed_file);
        if !pos_embed_path.is_file() {
            return Err(QwenAneVisionManifestError::MissingArtifact {
                file_name: self.pos_embed_file.clone(),
            });
        }
        if !has_sidecar_bundle_directory(
            model_directory,
            &self.vision_package_file,
            self.compiled_vision_tower_file.as_deref(),
        ) {
            return Err(QwenAneVisionManifestError::MissingArtifact {
                file_name: self.vision_package_file.clone(),
            });
        }
        Ok(())
    }

    fn measure_payload_bytes(
        &self,
        model_directory: &Path,
    ) -> Result<u64, QwenAneVisionManifestError> {
        let pos_bytes = fs::metadata(model_directory.join(&self.pos_embed_file))
            .map_err(|source| QwenAneVisionManifestError::MeasurePayload { source })?
            .len();
        let bundle_path = resolve_sidecar_bundle_path(
            model_directory,
            &self.vision_package_file,
            self.compiled_vision_tower_file.as_deref(),
        );
        let bundle_bytes = directory_payload_bytes(&bundle_path)
            .map_err(|source| QwenAneVisionManifestError::MeasurePayload { source })?;
        Ok(pos_bytes.saturating_add(bundle_bytes))
    }
}

fn validate_single_segment_name(
    field: &'static str,
    file_name: &str,
) -> Result<(), QwenAneVisionManifestError> {
    if is_single_segment_relative_name(file_name) {
        Ok(())
    } else {
        Err(QwenAneVisionManifestError::InvalidField {
            field,
            reason: "must be a single-segment relative file name",
        })
    }
}

#[cfg(test)]
#[path = "ane_vision_manifest_tests.rs"]
mod tests;
