//! Shared strict JSON configuration and flow-match scheduler parsing for
//! image-generation families (`flux2-klein`, `qwen-image-21`, and future
//! diffusion families; issue #3409).

use memory_policy::strict_json::DuplicateAwareJsonValue;
use serde::Deserialize;
use serde::de::DeserializeOwned;

/// Strict configuration parse or reviewed-profile check failure.
#[derive(Debug)]
pub enum ImageConfigParseError {
    Malformed {
        document: &'static str,
        source: serde_json::Error,
    },
    UnsupportedProfile {
        document: &'static str,
        field: &'static str,
    },
}

/// Parses one JSON configuration document with duplicate-key detection before
/// typed deserialization.
pub fn parse_strict_json_document<T: DeserializeOwned>(
    json_bytes: &[u8],
    document: &'static str,
) -> Result<T, ImageConfigParseError> {
    let duplicate_aware = serde_json::from_slice::<DuplicateAwareJsonValue>(json_bytes)
        .map_err(|source| ImageConfigParseError::Malformed { document, source })?;
    serde_json::from_value(duplicate_aware.0)
        .map_err(|source| ImageConfigParseError::Malformed { document, source })
}

/// Returns `UnsupportedProfile` unless `is_supported` holds for `(document, field)`.
pub fn require_profile_field(
    is_supported: bool,
    document: &'static str,
    field: &'static str,
) -> Result<(), ImageConfigParseError> {
    is_supported
        .then_some(())
        .ok_or(ImageConfigParseError::UnsupportedProfile { document, field })
}

/// Deserialized Diffusers `scheduler/scheduler_config.json` document shared by
/// flow-match Euler image families.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlowMatchSchedulerDocument {
    #[serde(rename = "_class_name")]
    pub class_name: String,
    #[serde(rename = "_diffusers_version")]
    pub diffusers_version: String,
    pub base_image_seq_len: u32,
    pub base_shift: f64,
    pub invert_sigmas: bool,
    pub max_image_seq_len: u32,
    pub max_shift: f64,
    pub num_train_timesteps: u32,
    pub shift: f64,
    pub shift_terminal: Option<f64>,
    pub stochastic_sampling: bool,
    pub time_shift_type: String,
    pub use_beta_sigmas: bool,
    pub use_dynamic_shifting: bool,
    pub use_exponential_sigmas: bool,
    pub use_karras_sigmas: bool,
}

/// Family-specific reviewed values inside `scheduler/scheduler_config.json`.
pub struct FlowMatchSchedulerExpectation {
    pub diffusers_version: &'static str,
    pub max_image_seq_len: u32,
    pub max_shift: f64,
    pub shift: f64,
    pub shift_terminal: Option<f64>,
}

/// Parses and validates `scheduler/scheduler_config.json` against the shared
/// `FlowMatchEulerDiscreteScheduler` invariants and family-specific parameters.
pub fn parse_and_validate_flow_match_scheduler(
    json_bytes: &[u8],
    expected: &FlowMatchSchedulerExpectation,
) -> Result<FlowMatchSchedulerDocument, ImageConfigParseError> {
    const DOCUMENT: &str = "scheduler/scheduler_config.json";
    let document: FlowMatchSchedulerDocument = parse_strict_json_document(json_bytes, DOCUMENT)?;
    let checks = [
        (
            document.class_name == "FlowMatchEulerDiscreteScheduler",
            "_class_name",
        ),
        (
            document.diffusers_version == expected.diffusers_version,
            "_diffusers_version",
        ),
        (document.base_image_seq_len == 256, "base_image_seq_len"),
        (document.base_shift == 0.5, "base_shift"),
        (!document.invert_sigmas, "invert_sigmas"),
        (
            document.max_image_seq_len == expected.max_image_seq_len,
            "max_image_seq_len",
        ),
        (document.max_shift == expected.max_shift, "max_shift"),
        (document.num_train_timesteps == 1_000, "num_train_timesteps"),
        (document.shift == expected.shift, "shift"),
        (
            document.shift_terminal == expected.shift_terminal,
            "shift_terminal",
        ),
        (!document.stochastic_sampling, "stochastic_sampling"),
        (document.time_shift_type == "exponential", "time_shift_type"),
        (!document.use_beta_sigmas, "use_beta_sigmas"),
        (document.use_dynamic_shifting, "use_dynamic_shifting"),
        (!document.use_exponential_sigmas, "use_exponential_sigmas"),
        (!document.use_karras_sigmas, "use_karras_sigmas"),
    ];
    for (is_supported, field) in checks {
        require_profile_field(is_supported, DOCUMENT, field)?;
    }
    Ok(document)
}

/// Declares a family-typed configuration error enum (`Malformed`,
/// `UnsupportedProfile`) and its `From<ImageConfigParseError>` conversion.
#[macro_export]
macro_rules! define_image_config_error {
    ($error_type:ident, $family_display_name:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, thiserror::Error)]
        pub enum $error_type {
            #[error(
                                        "malformed {family} {document} configuration",
                                        family = $family_display_name
                                    )]
            Malformed {
                document: &'static str,
                #[source]
                source: serde_json::Error,
            },
            #[error(
                                        "unsupported {family} profile in {document}: {field}",
                                        family = $family_display_name
                                    )]
            UnsupportedProfile {
                document: &'static str,
                field: &'static str,
            },
        }

        impl From<$crate::image_config_parsing::ImageConfigParseError> for $error_type {
            fn from(parse_error: $crate::image_config_parsing::ImageConfigParseError) -> Self {
                match parse_error {
                    $crate::image_config_parsing::ImageConfigParseError::Malformed {
                        document,
                        source,
                    } => Self::Malformed { document, source },
                    $crate::image_config_parsing::ImageConfigParseError::UnsupportedProfile {
                        document,
                        field,
                    } => Self::UnsupportedProfile { document, field },
                }
            }
        }
    };
}

#[cfg(test)]
#[path = "image_config_parsing_tests.rs"]
mod image_config_parsing_tests;
