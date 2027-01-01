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

/// Pre-baked `Shared Expert` (`2,048 -> 512 -> 2,048` + scalar gate) ANE
/// multifunction package descriptor inside `astronomical-ane-prefill.json` (#3662).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QwenAneSharedExpertSliceManifest {
    pub package_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_package_file: Option<String>,
    pub hidden_channels: usize,
    pub intermediate_channels: usize,
    pub tile_token_count: usize,
    pub contraction_part_width: usize,
    pub weight_encoding: QwenAnePrefillWeightEncoding,
    pub minimum_apple_silicon_generation: u32,
}

/// Pre-baked GDN `in_proj_z` (`2,048 -> 4,096`) ANE multifunction package
/// descriptor for concurrent overlap behind GPU `[qkv; b; a]` + GDN (#3662).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QwenAneAttnGateSliceManifest {
    pub package_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_package_file: Option<String>,
    pub input_channels: usize,
    pub output_channels: usize,
    /// Ordered global decoder layer indices packed into `layer_00..layer_{N-1}`.
    pub layer_indices: Vec<usize>,
    pub tile_token_count: usize,
    pub contraction_part_width: usize,
    pub weight_encoding: QwenAnePrefillWeightEncoding,
    pub minimum_apple_silicon_generation: u32,
}

/// Pre-baked heterogeneous `Attention-IN` (`12,352` GDN `[qkv; b; a; z]` +
/// `9,216` Full-Attn `[q; k; v]`) ANE multifunction package descriptor for deep
/// Thermal Offload Mode (#3662).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QwenAneAttentionInSliceManifest {
    pub package_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_package_file: Option<String>,
    pub input_channels: usize,
    /// Per-layer output channel counts (`len() == layer_count`).
    pub layer_output_channels: Vec<usize>,
    pub tile_token_count: usize,
    pub contraction_part_width: usize,
    pub weight_encoding: QwenAnePrefillWeightEncoding,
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
    /// Phase 3 (`#3662`): all-layer FP16 `Shared Expert` concurrent-overlap slice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_expert: Option<QwenAneSharedExpertSliceManifest>,
    /// Phase 3 (`#3662`): 30-layer GDN `in_proj_z` concurrent-overlap slice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attn_gate: Option<QwenAneAttnGateSliceManifest>,
    /// Phase 3 (`#3662`): all-layer heterogeneous `Attention-IN` deep thermal offload slice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attn_in: Option<QwenAneAttentionInSliceManifest>,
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
    /// Returns the host-compiled `.mlmodelc` path for a declared slice when
    /// shipped directly in the hybrid folder and present on disk.
    #[must_use]
    pub fn bundled_compiled_slice_path(
        &self,
        compiled_package_file: Option<&str>,
    ) -> Option<PathBuf> {
        let compiled_name = compiled_package_file?;
        let compiled_path = self.model_directory.join(compiled_name);
        compiled_path.is_dir().then_some(compiled_path)
    }

    /// Returns the portable `.mlpackage` path for a declared slice.
    #[must_use]
    pub fn portable_slice_package_path(&self, package_file: &str) -> PathBuf {
        self.model_directory.join(package_file)
    }

    /// Returns the host-compiled `Mixer OUT` `.mlmodelc` path if shipped directly
    /// in the hybrid folder and present on disk.
    #[must_use]
    pub fn bundled_compiled_mixer_out_path(&self) -> Option<PathBuf> {
        let slice = self.manifest.mixer_out.as_ref()?;
        self.bundled_compiled_slice_path(slice.compiled_package_file.as_deref())
    }

    /// Returns the portable `Mixer OUT` `.mlpackage` path if declared.
    #[must_use]
    pub fn portable_mixer_out_package_path(&self) -> Option<PathBuf> {
        let slice = self.manifest.mixer_out.as_ref()?;
        Some(self.portable_slice_package_path(&slice.package_file))
    }

    /// Computes a deterministic per-slice SHA-256 hex digest for
    /// `astro_neural_engine_program_cache` addressing (#3682).
    ///
    /// Keying each prefill slice by its own manifest section, source revision,
    /// MIL text, and weight blob identity ensures adding a sibling slice (for
    /// example adding `shared_expert` or `attn_in` beside `mixer_out`) never
    /// changes an unchanged slice's `.mlmodelc` path or busts macOS `aned`'s
    /// path-keyed E5 binary cache.
    #[must_use]
    pub fn slice_cache_digest<SliceManifest: Serialize>(
        &self,
        slice_name: &str,
        package_file: &str,
        slice_manifest: &SliceManifest,
    ) -> String {
        use sha2::{Digest, Sha256};

        let mut hasher = Sha256::new();
        hasher.update(b"astro-ane-prefill-slice-v1\0");
        hasher.update(slice_name.as_bytes());
        hasher.update([0]);
        hasher.update(self.manifest.source_revision.as_bytes());
        hasher.update([0]);
        hasher.update((self.manifest.layer_count as u64).to_le_bytes());
        if let Ok(slice_json) = serde_json::to_vec(slice_manifest) {
            hasher.update(&slice_json);
        }
        hash_mlpackage_identity(&mut hasher, &self.portable_slice_package_path(package_file));
        lowercase_hex::encode_lowercase_hex(&hasher.finalize())
    }
}

fn hash_mlpackage_identity(hasher: &mut sha2::Sha256, package_directory: &Path) {
    use sha2::Digest;
    use std::io::{Read, Seek, SeekFrom};

    const WEIGHT_SAMPLE_BYTES: usize = 64 * 1_024;
    let coreml_data = package_directory.join("Data").join("com.apple.CoreML");
    if let Ok(mil_bytes) = std::fs::read(coreml_data.join("model.mil")) {
        hasher.update(b"mil\0");
        hasher.update((mil_bytes.len() as u64).to_le_bytes());
        hasher.update(&mil_bytes);
    }
    let weight_path = coreml_data.join("weights").join("weight.bin");
    if let Ok(mut weight_file) = std::fs::File::open(weight_path)
        && let Ok(metadata) = weight_file.metadata()
    {
        let total_len = metadata.len();
        hasher.update(b"weights\0");
        hasher.update(total_len.to_le_bytes());
        let mut head =
            vec![0_u8; usize::try_from(total_len.min(WEIGHT_SAMPLE_BYTES as u64)).unwrap_or(0)];
        if weight_file.read_exact(&mut head).is_ok() {
            hasher.update(&head);
        }
        if total_len > WEIGHT_SAMPLE_BYTES as u64 {
            let tail_offset = total_len - WEIGHT_SAMPLE_BYTES as u64;
            let mut tail = vec![0_u8; WEIGHT_SAMPLE_BYTES];
            if weight_file.seek(SeekFrom::Start(tail_offset)).is_ok()
                && weight_file.read_exact(&mut tail).is_ok()
            {
                hasher.update(&tail);
            }
        }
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

    /// Revision suffix that also distinguishes dual-engine sidecars supporting
    /// `concurrent_overlap` (`-aneprefill-dual-<digest>`) from thermal-only
    /// sidecars (`-aneprefill-<digest>`) while preserving `contains("-aneprefill-")`.
    #[must_use]
    pub fn revision_with_manifest_digest_and_capabilities(
        base_revision: &str,
        manifest_sha256: &str,
        supports_concurrent_overlap: bool,
    ) -> String {
        let tag = if supports_concurrent_overlap {
            "aneprefill-dual"
        } else {
            "aneprefill"
        };
        sidecar_common::revision_with_sidecar_tag(base_revision, tag, manifest_sha256)
    }

    /// Whether this sidecar ships at least one Thermal Offload slice
    /// (`attn_in` or `mixer_out`).
    #[must_use]
    pub fn supports_thermal_offload(&self) -> bool {
        self.attn_in.is_some() || self.mixer_out.is_some()
    }

    /// Whether this sidecar ships Concurrent Overlap (`shared_expert`, with
    /// optional GDN `attn_gate`).
    #[must_use]
    pub fn supports_concurrent_overlap(&self) -> bool {
        self.shared_expert.is_some()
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
        if self.mixer_out.is_none()
            && self.shared_expert.is_none()
            && self.attn_gate.is_none()
            && self.attn_in.is_none()
        {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "mixer_out",
                reason: "manifest must declare at least one ANE prefill slice",
            });
        }
        self.validate_declared_slices(model_directory)
    }

    fn validate_declared_slices(
        &self,
        model_directory: &Path,
    ) -> Result<(), QwenAnePrefillManifestError> {
        if let Some(mixer_out) = self.mixer_out.as_ref() {
            mixer_out.validate_for_directory(model_directory)?;
        }
        if let Some(shared_expert) = self.shared_expert.as_ref() {
            shared_expert.validate_for_directory(model_directory)?;
        }
        if let Some(attn_gate) = self.attn_gate.as_ref() {
            attn_gate.validate_for_directory(model_directory, self.layer_count)?;
        }
        if let Some(attn_in) = self.attn_in.as_ref() {
            attn_in.validate_for_directory(model_directory, self.layer_count)?;
        }
        Ok(())
    }

    fn measure_payload_bytes(
        &self,
        model_directory: &Path,
    ) -> Result<u64, QwenAnePrefillManifestError> {
        let mut total_bytes = 0_u64;
        let slice_refs: [Option<(&str, Option<&str>)>; 4] = [
            self.mixer_out
                .as_ref()
                .map(|s| (s.package_file.as_str(), s.compiled_package_file.as_deref())),
            self.shared_expert
                .as_ref()
                .map(|s| (s.package_file.as_str(), s.compiled_package_file.as_deref())),
            self.attn_gate
                .as_ref()
                .map(|s| (s.package_file.as_str(), s.compiled_package_file.as_deref())),
            self.attn_in
                .as_ref()
                .map(|s| (s.package_file.as_str(), s.compiled_package_file.as_deref())),
        ];
        for (package_file, compiled_file) in slice_refs.into_iter().flatten() {
            let bundle_path = sidecar_common::resolve_sidecar_bundle_path(
                model_directory,
                package_file,
                compiled_file,
            );
            let bytes = sidecar_common::directory_payload_bytes(&bundle_path)
                .map_err(|source| QwenAnePrefillManifestError::MeasurePayload { source })?;
            total_bytes = total_bytes.saturating_add(bytes);
        }
        Ok(total_bytes)
    }
}

struct SliceFieldNames {
    package_file: &'static str,
    compiled_package_file: &'static str,
    tile_token_count: &'static str,
    contraction_part_width: &'static str,
    minimum_apple_silicon_generation: &'static str,
}

struct SliceCommonMetadata<'a> {
    fields: SliceFieldNames,
    package_file: &'a str,
    compiled_package_file: Option<&'a str>,
    tile_token_count: usize,
    contraction_part_width: usize,
    weight_encoding: QwenAnePrefillWeightEncoding,
    minimum_apple_silicon_generation: u32,
}

trait AnePrefillSliceMetadata {
    fn common_metadata(&self) -> SliceCommonMetadata<'_>;
}

macro_rules! impl_ane_slice_metadata {
    ($ty:ty, $prefix:literal) => {
        impl AnePrefillSliceMetadata for $ty {
            fn common_metadata(&self) -> SliceCommonMetadata<'_> {
                SliceCommonMetadata {
                    fields: SliceFieldNames {
                        package_file: concat!($prefix, ".package_file"),
                        compiled_package_file: concat!($prefix, ".compiled_package_file"),
                        tile_token_count: concat!($prefix, ".tile_token_count"),
                        contraction_part_width: concat!($prefix, ".contraction_part_width"),
                        minimum_apple_silicon_generation: concat!(
                            $prefix,
                            ".minimum_apple_silicon_generation"
                        ),
                    },
                    package_file: &self.package_file,
                    compiled_package_file: self.compiled_package_file.as_deref(),
                    tile_token_count: self.tile_token_count,
                    contraction_part_width: self.contraction_part_width,
                    weight_encoding: self.weight_encoding,
                    minimum_apple_silicon_generation: self.minimum_apple_silicon_generation,
                }
            }
        }
    };
}

impl_ane_slice_metadata!(QwenAneMixerOutSliceManifest, "mixer_out");
impl_ane_slice_metadata!(QwenAneSharedExpertSliceManifest, "shared_expert");
impl_ane_slice_metadata!(QwenAneAttnGateSliceManifest, "attn_gate");
impl_ane_slice_metadata!(QwenAneAttentionInSliceManifest, "attn_in");

fn validate_slice_common<T: AnePrefillSliceMetadata>(
    slice: &T,
    model_directory: &Path,
    positive_fields: &[(&'static str, usize)],
) -> Result<(), QwenAnePrefillManifestError> {
    let meta = slice.common_metadata();
    validate_single_segment_name(meta.fields.package_file, meta.package_file)?;
    if let Some(compiled) = meta.compiled_package_file {
        validate_single_segment_name(meta.fields.compiled_package_file, compiled)?;
    }
    if meta.tile_token_count == 0 {
        return Err(QwenAnePrefillManifestError::InvalidField {
            field: meta.fields.tile_token_count,
            reason: "must be positive",
        });
    }
    if meta.contraction_part_width == 0 {
        return Err(QwenAnePrefillManifestError::InvalidField {
            field: meta.fields.contraction_part_width,
            reason: "must be positive",
        });
    }
    for &(field, value) in positive_fields {
        if value == 0 {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field,
                reason: "must be positive",
            });
        }
    }
    if !meta.tile_token_count.is_multiple_of(32) {
        return Err(QwenAnePrefillManifestError::InvalidField {
            field: meta.fields.tile_token_count,
            reason: "must be a multiple of 32 for 64-byte IOSurface row alignment",
        });
    }
    if meta.minimum_apple_silicon_generation
        < meta.weight_encoding.minimum_apple_silicon_generation()
    {
        return Err(QwenAnePrefillManifestError::InvalidField {
            field: meta.fields.minimum_apple_silicon_generation,
            reason: "W8A8 encodings require minimum_apple_silicon_generation >= 2 (M2+)",
        });
    }
    if !sidecar_common::has_sidecar_bundle_directory(
        model_directory,
        meta.package_file,
        meta.compiled_package_file,
    ) {
        return Err(QwenAnePrefillManifestError::MissingArtifact {
            file_name: meta.package_file.to_owned(),
        });
    }
    Ok(())
}

impl QwenAneMixerOutSliceManifest {
    fn validate_for_directory(
        &self,
        model_directory: &Path,
    ) -> Result<(), QwenAnePrefillManifestError> {
        validate_slice_common(
            self,
            model_directory,
            &[
                ("mixer_out.input_channels", self.input_channels),
                ("mixer_out.output_channels", self.output_channels),
            ],
        )
    }
}

impl QwenAneSharedExpertSliceManifest {
    fn validate_for_directory(
        &self,
        model_directory: &Path,
    ) -> Result<(), QwenAnePrefillManifestError> {
        validate_slice_common(
            self,
            model_directory,
            &[
                ("shared_expert.hidden_channels", self.hidden_channels),
                (
                    "shared_expert.intermediate_channels",
                    self.intermediate_channels,
                ),
            ],
        )
    }
}

impl QwenAneAttnGateSliceManifest {
    fn validate_for_directory(
        &self,
        model_directory: &Path,
        total_layer_count: usize,
    ) -> Result<(), QwenAnePrefillManifestError> {
        if self.layer_indices.is_empty()
            || self
                .layer_indices
                .iter()
                .any(|&idx| idx >= total_layer_count)
        {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "attn_gate.layer_indices",
                reason: "must be non-empty with every index < layer_count",
            });
        }
        validate_slice_common(
            self,
            model_directory,
            &[
                ("attn_gate.input_channels", self.input_channels),
                ("attn_gate.output_channels", self.output_channels),
            ],
        )
    }
}

impl QwenAneAttentionInSliceManifest {
    fn validate_for_directory(
        &self,
        model_directory: &Path,
        total_layer_count: usize,
    ) -> Result<(), QwenAnePrefillManifestError> {
        if self.layer_output_channels.len() != total_layer_count
            || self.layer_output_channels.contains(&0)
        {
            return Err(QwenAnePrefillManifestError::InvalidField {
                field: "attn_in.layer_output_channels",
                reason: "must match layer_count with positive widths",
            });
        }
        validate_slice_common(
            self,
            model_directory,
            &[("attn_in.input_channels", self.input_channels)],
        )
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
