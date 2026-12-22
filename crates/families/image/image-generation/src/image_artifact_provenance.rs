//! Shared provenance identity and revision verification for reviewed image artifacts.
//!
//! Every image family verifies that a discovered directory carries a recognized
//! canonical or provider-prefixed model identifier, an immutable 40-character
//! hexadecimal Git revision, and the reviewed license SPDX identifier before
//! trusting local weight files.

use model_discovery::ImageDirectoryEvidence;

const IMMUTABLE_HEX_REVISION_LENGTH: usize = 40;

/// Discovery provenance required before local bytes may claim a reviewed image build.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageArtifactProvenance {
    model_id: String,
    revision: String,
    license_identifier: String,
}

impl ImageArtifactProvenance {
    /// Builds provenance from the evidence shallow directory verification established.
    #[must_use]
    pub fn from_directory_evidence(evidence: ImageDirectoryEvidence) -> Self {
        Self::new(
            evidence.provider_model_id,
            evidence.revision,
            evidence.license.spdx_identifier(),
        )
    }

    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        revision: impl Into<String>,
        license_identifier: impl Into<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            revision: revision.into(),
            license_identifier: license_identifier.into(),
        }
    }

    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    #[must_use]
    pub fn license_identifier(&self) -> &str {
        &self.license_identifier
    }

    #[must_use]
    pub fn into_revision(self) -> String {
        self.revision
    }

    /// Whether `revision` is an immutable 40-character hexadecimal Git SHA.
    #[must_use]
    pub fn records_immutable_revision(&self) -> bool {
        is_immutable_hex_revision(&self.revision)
    }

    /// Whether this provenance matches the expected license, immutable revision,
    /// and canonical or provider-prefixed model identifier of one reviewed build.
    #[must_use]
    pub fn matches_published_build(
        &self,
        canonical_model_id: &str,
        provider_model_id: &str,
        expected_license_identifier: &str,
    ) -> bool {
        self.license_identifier == expected_license_identifier
            && identifies_published_build(&self.model_id, canonical_model_id, provider_model_id)
            && self.records_immutable_revision()
    }
}

/// Whether `candidate_model_id` names `canonical_model_id`, `provider_model_id`,
/// or a `<owner>/<canonical_model_id>` repository string.
#[must_use]
pub fn identifies_published_build(
    candidate_model_id: &str,
    canonical_model_id: &str,
    provider_model_id: &str,
) -> bool {
    candidate_model_id == canonical_model_id
        || candidate_model_id == provider_model_id
        || candidate_model_id.rsplit('/').next() == Some(canonical_model_id)
}

/// Whether `revision` is a 40-character ASCII hexadecimal commit SHA.
#[must_use]
pub fn is_immutable_hex_revision(revision: &str) -> bool {
    revision.len() == IMMUTABLE_HEX_REVISION_LENGTH
        && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
#[path = "image_artifact_provenance_tests.rs"]
mod image_artifact_provenance_tests;
