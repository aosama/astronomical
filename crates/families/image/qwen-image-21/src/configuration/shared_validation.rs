use memory_policy::strict_json::DuplicateAwareJsonValue;
use serde::Deserialize;
use thiserror::Error;

/// A rejected Qwen-Image-2.1 configuration before any weight descriptor reaches an engine.
#[derive(Debug, Error)]
pub enum QwenImage21ConfigError {
    #[error("malformed Qwen-Image-2.1 {document} configuration")]
    Malformed {
        document: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("unsupported Qwen-Image-2.1 profile in {document}: {field}")]
    UnsupportedProfile {
        document: &'static str,
        field: &'static str,
    },
}

/// Parses one config document with duplicate-key detection before the typed read.
pub(super) fn parse_document<T: serde::de::DeserializeOwned>(
    json_bytes: &[u8],
    document: &'static str,
) -> Result<T, QwenImage21ConfigError> {
    let duplicate_aware = serde_json::from_slice::<DuplicateAwareJsonValue>(json_bytes)
        .map_err(|source| QwenImage21ConfigError::Malformed { document, source })?;
    serde_json::from_value(duplicate_aware.0)
        .map_err(|source| QwenImage21ConfigError::Malformed { document, source })
}

/// Fails with `UnsupportedProfile` unless the reviewed value holds.
pub(super) fn require(
    condition: bool,
    document: &'static str,
    field: &'static str,
) -> Result<(), QwenImage21ConfigError> {
    condition
        .then_some(())
        .ok_or(QwenImage21ConfigError::UnsupportedProfile { document, field })
}

/// The quantization block every reviewed component config carries.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct QuantizationDocument {
    pub(super) bits: u32,
    pub(super) group_size: u32,
    mode: String,
}

/// The reviewed artifact quantizes every projection the same way: 4-bit affine in 64-wide
/// groups. Anything else means the package is not the one the profiles describe.
pub(super) fn reviewed_quantization(
    quantization: &QuantizationDocument,
    document: &'static str,
) -> Result<(), QwenImage21ConfigError> {
    require(
        quantization.bits == 4 && quantization.group_size == 64 && quantization.mode == "affine",
        document,
        "quantization",
    )
}

#[must_use]
pub const fn quantized_row_count(input_features: usize, bits: u32) -> usize {
    input_features * (bits as usize) / 32
}

#[must_use]
pub const fn quantized_group_count(input_features: usize, group_size: u32) -> usize {
    input_features / (group_size as usize)
}
