//! Manifest describing pre-baked Apple Neural Engine text-prefill sidecars
//! (`astronomical-ane-prefill.json`) inside a hybrid GPU + ANE Qwen3.5 or Qwen4
//! model folder (issue #3661, extensible for #3662).
//!
//! Unlike the vision tower sidecar (which strips GPU vision tensors), text
//! prefill sidecars leave GPU safetensors intact so `T = 1` decode, `W = 16`
//! `DFlash2` verification, and `< tile_token_count` prompt tails execute on
//! GPU without padding overhead. All file references are single-segment
//! relative names so bundles stay portable across machines.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::ane_sidecar_common as sidecar_common;

/// File name of the Qwen ANE text-prefill sidecar manifest inside a hybrid model directory.
pub const QWEN_ANE_PREFILL_MANIFEST_FILE_NAME: &str = "astronomical-ane-prefill.json";

/// Current schema version for `astronomical-ane-prefill.json`.
pub const QWEN_ANE_PREFILL_FORMAT_VERSION: u32 = 1;

/// Proven optimal `Mixer OUT` spatial tile width (`T = 512`, 0.962x GPU on M5 Pro, #3661).
pub const DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS: usize = 512;

/// Weight and activation encoding baked into a prefill ANE sidecar slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenAnePrefillWeightEncoding {
    /// CoreML8 `PreScaledW8A8` (`5` ANE ops; caller pre-scales inputs into
    /// `[-1, 1]` on GPU and restores per-token peak during output transpose).
    /// Requires M2+ (`A14+`) for native `int8` weight streaming.
    PreScaledW8A8,
    /// CoreML8 `DynamicW8A8` (`13` ANE ops; self-contained in-ANE dynamic
    /// per-token rescaling). Requires M2+ (`A14+`).
    DynW8,
    /// Dense FP16 (`0.625 GB` for 40L `4096 -> 2048`; universal M1–M5).
    Fp16,
}

impl QwenAnePrefillWeightEncoding {
    /// Minimum Apple Silicon M-series generation required to execute this
    /// encoding natively without `int8 -> fp16` weight folding (`M2` for W8A8,
    /// `M1` for FP16).
    #[must_use]
    pub const fn minimum_apple_silicon_generation(self) -> u32 {
        match self {
            Self::PreScaledW8A8 | Self::DynW8 => 2,
            Self::Fp16 => 1,
        }
    }

    /// Wire/UI label for this weight encoding.
    #[must_use]
    pub const fn wire_label(self) -> &'static str {
        match self {
            Self::PreScaledW8A8 => "pre_scaled_w8a8",
            Self::DynW8 => "dyn_w8",
            Self::Fp16 => "fp16",
        }
    }
}

/// Pre-baked `Mixer OUT` (`linear_attn.out_proj` + `self_attn.o_proj`) ANE
/// multifunction package descriptor inside `astronomical-ane-prefill.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QwenAneMixerOutSliceManifest {
    /// Portable Core ML `.mlpackage` directory (single-segment relative name).
    pub package_file: String,
    /// Optional host-compiled `.mlmodelc` directory (single-segment relative name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_package_file: Option<String>,
    pub input_channels: usize,
    pub output_channels: usize,
    pub tile_token_count: usize,
    pub contraction_part_width: usize,
    pub weight_encoding: QwenAnePrefillWeightEncoding,
    /// Minimum Apple Silicon generation (`2` for `M2+` W8A8, `1` for `M1+` FP16).
    pub minimum_apple_silicon_generation: u32,
}

/// Serialized manifest written beside a hybrid Qwen3.5 / Qwen4 model's
/// pre-baked ANE text-prefill slices (`astronomical-ane-prefill.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QwenAnePrefillManifest {
    pub format_version: u32,
    pub source_revision: String,
    pub layer_count: usize,
    /// Phase 2 (`#3661`): all-layer `Mixer OUT` (`4,096 -> 2,048`) Thermal Offload slice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixer_out: Option<QwenAneMixerOutSliceManifest>,
    pub content_sha256: String,
}

/// Validated on-disk ANE text-prefill sidecar bundle discovered inside a hybrid model directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedQwenAnePrefillSidecar {
    pub manifest: QwenAnePrefillManifest,
    pub manifest_sha256: String,
    pub sidecar_payload_bytes: u64,
    pub model_directory: PathBuf,
}

impl ValidatedQwenAnePrefillSidecar {
    /// Returns the host-compiled `Mixer OUT` `.mlmodelc` path if shipped directly
    /// in the hybrid folder and present on disk.
    #[must_use]
    pub fn bundled_compiled_mixer_out_path(&self) -> Option<PathBuf> {
        let slice = self.manifest.mixer_out.as_ref()?;
        let compiled_name = slice.compiled_package_file.as_deref()?;
        let compiled_path = self.model_directory.join(compiled_name);
        compiled_path.is_dir().then_some(compiled_path)
    }

    /// Returns the portable `Mixer OUT` `.mlpackage` path if declared.
    #[must_use]
    pub fn portable_mixer_out_package_path(&self) -> Option<PathBuf> {
        let slice = self.manifest.mixer_out.as_ref()?;
        Some(self.model_directory.join(&slice.package_file))
    }
}

/// Why `astronomical-ane-prefill.json` or its referenced files failed validation.
#[derive(Debug, Error)]
pub enum QwenAnePrefillManifestError {
    #[error("failed to read {QWEN_ANE_PREFILL_MANIFEST_FILE_NAME}: {source}")]
    ReadManifest { source: std::io::Error },
    #[error("failed to parse {QWEN_ANE_PREFILL_MANIFEST_FILE_NAME}: {source}")]
    ParseManifest { source: serde_json::Error },
    #[error("unsupported ANE prefill manifest format_version {version}")]
    UnsupportedFormatVersion { version: u32 },
    #[error("invalid ANE prefill manifest field '{field}': {reason}")]
    InvalidField {
        field: &'static str,
        reason: &'static str,
    },
    #[error("missing ANE prefill sidecar artifact '{file_name}'")]
    MissingArtifact { file_name: String },
    #[error("failed to measure ANE prefill sidecar payload bytes: {source}")]
    MeasurePayload { source: std::io::Error },
}

impl QwenAnePrefillManifest {
    /// Reads and validates `astronomical-ane-prefill.json` if present in
    /// `model_directory`. Returns `Ok(None)` when the file does not exist.
    pub fn read_optional_from_directory(
        model_directory: &Path,
    ) -> Result<Option<ValidatedQwenAnePrefillSidecar>, QwenAnePrefillManifestError> {
        let Some((manifest_bytes, manifest_sha256)) =
            sidecar_common::read_optional_sidecar_manifest_bytes(
                model_directory,
                QWEN_ANE_PREFILL_MANIFEST_FILE_NAME,
            )
            .map_err(|source| QwenAnePrefillManifestError::ReadManifest { source })?
        else {
            return Ok(None);
        };
        let manifest: Self = serde_json::from_slice(&manifest_bytes)
            .map_err(|source| QwenAnePrefillManifestError::ParseManifest { source })?;
        manifest.validate_for_directory(model_directory)?;
        let sidecar_payload_bytes = manifest.measure_payload_bytes(model_directory)?;
        Ok(Some(ValidatedQwenAnePrefillSidecar {
            manifest,
            manifest_sha256,
            sidecar_payload_bytes,
            model_directory: model_directory.to_path_buf(),
        }))
    }

    /// Revision suffix mixed into the hybrid model's revision so
    /// `astro_ssd_prompt_cache` keys stay isolated when ANE prefill slices change.
    #[must_use]
    pub fn revision_with_manifest_digest(base_revision: &str, manifest_sha256: &str) -> String {
        sidecar_common::revision_with_sidecar_tag(base_revision, "aneprefill", manifest_sha256)
    }

    /// Validates schema invariants and confirms every referenced sidecar directory exists.
    pub fn validate_for_directory(
        &self,
        model_directory: &Path,
    ) -> Result<(), QwenAnePrefillManifestError> {
        if self.format_version != QWEN_ANE_PREFILL_FORMAT_VERSION {
            return Err(QwenAnePrefillManifestError::UnsupportedFormatVersion {
                version: self.format_version,
            });
        }
        if self.layer_count == 0 {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "layer_count",
                reason: "must be positive",
            });
        }
        if self.content_sha256.trim().is_empty() {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "content_sha256",
                reason: "must not be empty",
            });
        }
        let Some(mixer_out) = self.mixer_out.as_ref() else {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "mixer_out",
                reason: "manifest must declare at least one ANE prefill slice",
            });
        };
        mixer_out.validate_for_directory(model_directory)
    }

    fn measure_payload_bytes(
        &self,
        model_directory: &Path,
    ) -> Result<u64, QwenAnePrefillManifestError> {
        let Some(mixer_out) = self.mixer_out.as_ref() else {
            return Ok(0);
        };
        let bundle_path = sidecar_common::resolve_sidecar_bundle_path(
            model_directory,
            &mixer_out.package_file,
            mixer_out.compiled_package_file.as_deref(),
        );
        sidecar_common::directory_payload_bytes(&bundle_path)
            .map_err(|source| QwenAnePrefillManifestError::MeasurePayload { source })
    }
}

impl QwenAneMixerOutSliceManifest {
    fn validate_for_directory(
        &self,
        model_directory: &Path,
    ) -> Result<(), QwenAnePrefillManifestError> {
        validate_single_segment_name("mixer_out.package_file", &self.package_file)?;
        if let Some(compiled) = self.compiled_package_file.as_deref() {
            validate_single_segment_name("mixer_out.compiled_package_file", compiled)?;
        }
        let positive_fields = [
            ("mixer_out.input_channels", self.input_channels),
            ("mixer_out.output_channels", self.output_channels),
            ("mixer_out.tile_token_count", self.tile_token_count),
            (
                "mixer_out.contraction_part_width",
                self.contraction_part_width,
            ),
        ];
        for (field, value) in positive_fields {
            if value == 0 {
                return Err(QwenAnePrefillManifestError::InvalidField {
                    field,
                    reason: "must be positive",
                });
            }
        }
        if !self.tile_token_count.is_multiple_of(32) {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "mixer_out.tile_token_count",
                reason: "must be a multiple of 32 for 64-byte IOSurface row alignment",
            });
        }
        if self.minimum_apple_silicon_generation
            < self.weight_encoding.minimum_apple_silicon_generation()
        {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "mixer_out.minimum_apple_silicon_generation",
                reason: "W8A8 encodings require minimum_apple_silicon_generation >= 2 (M2+)",
            });
        }
        if !sidecar_common::has_sidecar_bundle_directory(
            model_directory,
            &self.package_file,
            self.compiled_package_file.as_deref(),
        ) {
            return Err(QwenAnePrefillManifestError::MissingArtifact {
                file_name: self.package_file.clone(),
            });
        }
        Ok(())
    }
}

fn validate_single_segment_name(
    field: &'static str,
    file_name: &str,
) -> Result<(), QwenAnePrefillManifestError> {
    if sidecar_common::is_single_segment_relative_name(file_name) {
        Ok(())
    } else {
        Err(QwenAnePrefillManifestError::InvalidField {
            field,
            reason: "must be a single-segment relative file name",
        })
    }
}

#[cfg(test)]
#[path = "ane_prefill_manifest_tests.rs"]
mod tests;
