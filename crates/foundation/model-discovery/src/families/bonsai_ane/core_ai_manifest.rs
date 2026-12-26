//! Optional macOS 27+ Apple `CoreAI` ahead-of-time (`.aimodelc`) and portable
//! (`.aimodel`) bundle manifest metadata and SoC-aware artifact resolution
//! (issue #3544).
//!
//! A pure-ANE bundle always declares its macOS 14–27 Core ML `.mlmodelc` files
//! (`output_head_file`, `chunks[*].file_name`, `drafter.drafter_file`,
//! `vision.vision_tower_file`). When `core_ai` is present in
//! `astronomical-ane-model.json`, a macOS 27+ host resolves components in exact
//! priority order:
//! 1. Architecture-matched ahead-of-time `.aimodelc` (`architecture_files[arch]`,
//!    for example `"h17s" -> "chunk_00.h17s.aimodelc"`) when present on disk.
//! 2. Portable `.aimodel` (`portable_file`) for persistent `AIModelCache`
//!    one-time specialization when present on disk.
//! 3. Universal macOS 14–27 Core ML `.mlmodelc` fallback.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::manifest::{BonsaiAneManifest, BonsaiAneManifestError, validate_single_segment_name};

/// `CoreAI` companions for one logical bundle component (`output_head`, one
/// decoder chunk, `drafter`, or `vision_tower`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BonsaiAneCoreAiComponentFiles {
    /// Optional portable `.aimodel` asset specialized once into persistent
    /// `AIModelCache` on macOS 27+ when no SoC-matched `.aimodelc` is shipped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub portable_file: Option<String>,
    /// Map from `AIModel.deviceArchitectureName` (such as `"h17s"`) to a
    /// single-segment pre-compiled `.aimodelc` bundle inside the model folder.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub architecture_files: BTreeMap<String, String>,
}

/// Optional `core_ai` section inside `astronomical-ane-model.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BonsaiAneCoreAiManifest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_head: Option<BonsaiAneCoreAiComponentFiles>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chunks: Vec<BonsaiAneCoreAiComponentFiles>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<BonsaiAneCoreAiComponentFiles>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_tower: Option<BonsaiAneCoreAiComponentFiles>,
}

/// Which runtime artifact format was selected for a bundle component on this host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedBonsaiAneArtifactKind {
    /// Ahead-of-time chip-specialized `.aimodelc` matching `AIModel.deviceArchitectureName`.
    PrecompiledCoreAi { architecture: String },
    /// Portable `.aimodel` eligible for `AIModel.specialize(..., cachePolicy: .persistent)`.
    PortableCoreAi,
    /// Universal macOS 14–27 Core ML `.mlmodelc` directory.
    CoreMlCompiled,
}

/// Concrete on-disk artifact resolved for one pure-ANE bundle component.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedBonsaiAneArtifact {
    pub kind: ResolvedBonsaiAneArtifactKind,
    pub file_name: String,
    pub path: PathBuf,
}

pub(super) fn validate_core_ai_manifest(
    core_ai: &BonsaiAneCoreAiManifest,
    expected_chunk_count: usize,
) -> Result<(), BonsaiAneManifestError> {
    if !core_ai.chunks.is_empty() && core_ai.chunks.len() != expected_chunk_count {
        return Err(BonsaiAneManifestError::InvalidField {
            reason: "core_ai.chunks must either be empty or match chunks.len()",
        });
    }
    if let Some(output_head) = &core_ai.output_head {
        validate_component_files(output_head)?;
    }
    for chunk_files in &core_ai.chunks {
        validate_component_files(chunk_files)?;
    }
    if let Some(drafter) = &core_ai.drafter {
        validate_component_files(drafter)?;
    }
    if let Some(vision_tower) = &core_ai.vision_tower {
        validate_component_files(vision_tower)?;
    }
    Ok(())
}

fn validate_component_files(
    component: &BonsaiAneCoreAiComponentFiles,
) -> Result<(), BonsaiAneManifestError> {
    if let Some(portable_file) = &component.portable_file {
        validate_single_segment_name(portable_file)?;
    }
    for (architecture, file_name) in &component.architecture_files {
        let valid_arch = !architecture.is_empty()
            && architecture
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-');
        if !valid_arch {
            return Err(BonsaiAneManifestError::InvalidField {
                reason: "core_ai architecture names must be non-empty ASCII alphanumeric identifiers",
            });
        }
        validate_single_segment_name(file_name)?;
    }
    Ok(())
}

/// Resolves one component against `bundle_directory` using the 3-tier ladder:
/// SoC-matched `.aimodelc` -> portable `.aimodel` -> `.mlmodelc` fallback.
#[must_use]
pub fn resolve_component_artifact(
    bundle_directory: &Path,
    core_ml_file_name: &str,
    core_ai_component: Option<&BonsaiAneCoreAiComponentFiles>,
    core_ai_available: bool,
    device_architecture: Option<&str>,
) -> ResolvedBonsaiAneArtifact {
    if core_ai_available && let Some(component) = core_ai_component {
        if let Some(arch) = device_architecture
            && let Some(aot_file) = component.architecture_files.get(arch)
        {
            let candidate_path = bundle_directory.join(aot_file);
            if candidate_path.exists() {
                return ResolvedBonsaiAneArtifact {
                    kind: ResolvedBonsaiAneArtifactKind::PrecompiledCoreAi {
                        architecture: arch.to_owned(),
                    },
                    file_name: aot_file.clone(),
                    path: candidate_path,
                };
            }
        }
        if let Some(portable_file) = &component.portable_file {
            let candidate_path = bundle_directory.join(portable_file);
            if candidate_path.exists() {
                return ResolvedBonsaiAneArtifact {
                    kind: ResolvedBonsaiAneArtifactKind::PortableCoreAi,
                    file_name: portable_file.clone(),
                    path: candidate_path,
                };
            }
        }
    }
    ResolvedBonsaiAneArtifact {
        kind: ResolvedBonsaiAneArtifactKind::CoreMlCompiled,
        file_name: core_ml_file_name.to_owned(),
        path: bundle_directory.join(core_ml_file_name),
    }
}

impl BonsaiAneManifest {
    /// Resolves `output_head` across ahead-of-time `CoreAI`, portable `CoreAI`,
    /// and universal Core ML `.mlmodelc`.
    #[must_use]
    pub fn resolve_output_head_artifact(
        &self,
        bundle_directory: &Path,
        core_ai_available: bool,
        device_architecture: Option<&str>,
    ) -> ResolvedBonsaiAneArtifact {
        let component = self
            .core_ai
            .as_ref()
            .and_then(|section| section.output_head.as_ref());
        resolve_component_artifact(
            bundle_directory,
            &self.output_head_file,
            component,
            core_ai_available,
            device_architecture,
        )
    }

    /// Resolves decoder `chunk_index` across ahead-of-time `CoreAI`, portable
    /// `CoreAI`, and universal Core ML `.mlmodelc`.
    #[must_use]
    pub fn resolve_chunk_artifact(
        &self,
        bundle_directory: &Path,
        chunk_index: usize,
        core_ai_available: bool,
        device_architecture: Option<&str>,
    ) -> Option<ResolvedBonsaiAneArtifact> {
        let chunk = self.chunks.get(chunk_index)?;
        let component = self
            .core_ai
            .as_ref()
            .and_then(|section| section.chunks.get(chunk_index));
        Some(resolve_component_artifact(
            bundle_directory,
            &chunk.file_name,
            component,
            core_ai_available,
            device_architecture,
        ))
    }

    /// Resolves the optional bundled DFlash2 drafter across `CoreAI` and Core ML.
    #[must_use]
    pub fn resolve_drafter_artifact(
        &self,
        bundle_directory: &Path,
        core_ai_available: bool,
        device_architecture: Option<&str>,
    ) -> Option<ResolvedBonsaiAneArtifact> {
        let drafter = self.drafter.as_ref()?;
        let component = self
            .core_ai
            .as_ref()
            .and_then(|section| section.drafter.as_ref());
        Some(resolve_component_artifact(
            bundle_directory,
            &drafter.drafter_file,
            component,
            core_ai_available,
            device_architecture,
        ))
    }

    /// Resolves the optional bundled Vision Transformer across `CoreAI` and Core ML.
    #[must_use]
    pub fn resolve_vision_artifact(
        &self,
        bundle_directory: &Path,
        core_ai_available: bool,
        device_architecture: Option<&str>,
    ) -> Option<ResolvedBonsaiAneArtifact> {
        let vision = self.vision.as_ref()?;
        let component = self
            .core_ai
            .as_ref()
            .and_then(|section| section.vision_tower.as_ref());
        Some(resolve_component_artifact(
            bundle_directory,
            &vision.vision_tower_file,
            component,
            core_ai_available,
            device_architecture,
        ))
    }
}

#[cfg(test)]
#[path = "core_ai_manifest_tests.rs"]
mod tests;
