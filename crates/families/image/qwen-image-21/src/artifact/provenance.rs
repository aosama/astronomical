//! Provenance and license identity for the reviewed Qwen-Image-2.1 artifact.

use std::ops::Deref;

use image_generation::image_artifact_provenance::ImageArtifactProvenance;

/// The artifact's official model identifier, as the catalog and provenance record it.
pub const QWEN_IMAGE_21_OFFICIAL_MODEL_ID: &str = "Qwen-Image-2.1-MLX-4bit";
/// The provider-prefixed identity the reviewed package is published under.
pub const QWEN_IMAGE_21_PROVIDER_MODEL_ID: &str = "mlx-community/Qwen-Image-2.1-MLX-4bit";
/// The license family the reviewed package carries.
pub const QWEN_IMAGE_21_LICENSE_IDENTIFIER: &str = "qwen-research";

/// Discovery provenance required before local bytes may claim the reviewed profile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QwenImage21ArtifactProvenance(ImageArtifactProvenance);

impl QwenImage21ArtifactProvenance {
    /// The provenance discovery's folder check proved.
    pub fn from_directory_evidence(evidence: model_discovery::ImageDirectoryEvidence) -> Self {
        Self(ImageArtifactProvenance::from_directory_evidence(evidence))
    }

    pub fn new(
        model_id: impl Into<String>,
        revision: impl Into<String>,
        license_identifier: impl Into<String>,
    ) -> Self {
        Self(ImageArtifactProvenance::new(
            model_id,
            revision,
            license_identifier,
        ))
    }

    pub fn official() -> Self {
        Self::new(
            QWEN_IMAGE_21_PROVIDER_MODEL_ID,
            QWEN_IMAGE_21_OFFICIAL_REVISION,
            QWEN_IMAGE_21_LICENSE_IDENTIFIER,
        )
    }
}

impl Deref for QwenImage21ArtifactProvenance {
    type Target = ImageArtifactProvenance;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// License metadata exposed without treating a directory or model name as authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QwenImage21License;

impl QwenImage21License {
    /// The license family's short identifier, as provenance records it.
    pub const fn identifier(&self) -> &'static str {
        QWEN_IMAGE_21_LICENSE_IDENTIFIER
    }

    /// The human-readable license name.
    pub const fn display_name(&self) -> &'static str {
        "Qwen Research License Agreement"
    }
}

/// The Hub revision of the reviewed snapshot that `official()` records. Content checks, not
/// this SHA, are what validate a package — this constant exists so callers can construct the
/// matching provenance once instead of copying the SHA around.
const QWEN_IMAGE_21_OFFICIAL_REVISION: &str = "4db4e8c0c0e7a1debf0320415bec8388e888494c";
