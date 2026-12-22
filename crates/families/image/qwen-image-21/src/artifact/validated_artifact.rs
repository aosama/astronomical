//! The validated Qwen-Image-2.1 artifact and retained file handles, specialized
//! over [`image_generation::image_validated_artifact`].

use artifact_validation::ValidatedWeightsFile;
use image_generation::image_validated_artifact::{
    DiffusionArtifactSpec, RetainedDiffusionArtifactFiles, ValidatedDiffusionArtifact,
};

use super::{QwenImage21ArtifactError, QwenImage21License};
use crate::configuration::{
    QwenImage21PipelineConfig, QwenImage21SchedulerConfig, QwenImage21TextEncoderConfig,
    QwenImage21TransformerConfig, QwenImage21VaeConfig,
};
use crate::inventory::QwenImage21TensorInventory;

#[derive(Debug)]
pub struct QwenImage21ArtifactSpec;

impl DiffusionArtifactSpec for QwenImage21ArtifactSpec {
    type License = QwenImage21License;
    type ExtraMetadata = ();
    type PipelineConfig = QwenImage21PipelineConfig;
    type SchedulerConfig = QwenImage21SchedulerConfig;
    type TextEncoderConfig = QwenImage21TextEncoderConfig;
    type TransformerConfig = QwenImage21TransformerConfig;
    type VaeConfig = QwenImage21VaeConfig;
    type TensorInventory = QwenImage21TensorInventory;
    type ComponentWeights = ValidatedWeightsFile;
    type ArtifactError = QwenImage21ArtifactError;

    fn artifact_file_error(file_name: String) -> Self::ArtifactError {
        QwenImage21ArtifactError::ArtifactFile { file_name }
    }
}

/// A validated artifact: the checked configs and the tensor inventories of all
/// three components, with one retained file handle per weight file.
pub type ValidatedQwenImage21Artifact = ValidatedDiffusionArtifact<QwenImage21ArtifactSpec>;

/// Exact file owners transferred once to the concrete MLX engine.
pub type QwenImage21RetainedArtifactFiles = RetainedDiffusionArtifactFiles<ValidatedWeightsFile>;
