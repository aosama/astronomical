use image_generation::image_config_parsing::{
    ImageConfigParseError, parse_strict_json_document, require_profile_field,
};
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

impl From<ImageConfigParseError> for QwenImage21ConfigError {
    fn from(parse_error: ImageConfigParseError) -> Self {
        match parse_error {
            ImageConfigParseError::Malformed { document, source } => {
                Self::Malformed { document, source }
            }
            ImageConfigParseError::UnsupportedProfile { document, field } => {
                Self::UnsupportedProfile { document, field }
            }
        }
    }
}

/// Parses one config document with duplicate-key detection before the typed read.
pub(super) fn parse_document<T: serde::de::DeserializeOwned>(
    json_bytes: &[u8],
    document: &'static str,
) -> Result<T, QwenImage21ConfigError> {
    Ok(parse_strict_json_document(json_bytes, document)?)
}

/// Fails with `UnsupportedProfile` unless the reviewed value holds.
pub(super) fn require(
    condition: bool,
    document: &'static str,
    field: &'static str,
) -> Result<(), QwenImage21ConfigError> {
    Ok(require_profile_field(condition, document, field)?)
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
