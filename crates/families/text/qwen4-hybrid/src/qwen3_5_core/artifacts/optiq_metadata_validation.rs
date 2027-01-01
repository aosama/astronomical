use std::collections::HashMap;
use std::path::Path;

use crate::artifact_validation::{RequiredFileProfile, ValidatedRequiredFile};
use crate::qwen3_5_core::quantizations::producers::detect_quantization_producer_in_directory;

use super::{Qwen3_5ArtifactValidationError, Qwen3_5Config};

/// Adds the OptiQ metadata file to the required-file profiles when the
/// artifact carries one, preferring `optiq/metadata.json` over the legacy
/// root name so current artifacts get the config cross-check too.
///
/// The producer is logged here, at the one place every artifact load passes
/// through, so a mismatch report can be read against who wrote the artifact.
pub(super) fn register_optional_optiq_metadata(
    required_file_profiles: &mut Vec<RequiredFileProfile>,
    model_directory: &Path,
) {
    tracing::debug!(
        quantization_producer = ?detect_quantization_producer_in_directory(model_directory),
        "detected quantization producer"
    );
    qwen_format::artifacts::sharded_validation::register_optional_optiq_metadata(
        required_file_profiles,
        model_directory,
    );
}

/// Cross-checks the registered OptiQ metadata against the parsed config.
/// Artifacts without OptiQ metadata (plain mlx-lm, oQ) pass untouched.
pub(super) fn validate_optional_optiq_metadata(
    required_files: &HashMap<String, ValidatedRequiredFile>,
    config: &Qwen3_5Config,
) -> Result<(), Qwen3_5ArtifactValidationError> {
    qwen_format::artifacts::sharded_validation::validate_optional_optiq_metadata(
        required_files,
        config,
        super::MAXIMUM_INDEX_BYTES,
    )
}

#[cfg(test)]
mod optiq_metadata_validation_tests;
