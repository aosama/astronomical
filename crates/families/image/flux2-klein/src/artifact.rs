//! Descriptor-retaining validation of a FLUX.2 Klein 4B artifact in either
//! reviewed build: the BF16 Diffusers tree, or the 4-bit MLX build (issue
//! #1904). The validator detects the layout once and dispatches; both paths
//! hand back the same validated artifact, with inventories in Diffusers names,
//! so nothing downstream branches on the layout except the tensor store.

use std::collections::BTreeMap;
use std::path::Path;

use artifact_validation::{RawSafetensorsInventory, ValidatedRequiredFile, ValidatedWeightsFile};
use image_generation::image_artifact_files::{
    open_image_weights_with_inventory, open_named_image_files, open_required_image_file,
    read_bounded_image_document, read_named_image_document,
};
use image_generation::image_validated_artifact::{
    ComponentShardCount, DiffusionArtifactSpec, RetainedDiffusionArtifactFiles,
    ValidatedDiffusionArtifact, ValidatedDiffusionArtifactInputs,
    measure_image_artifact_validation,
};
use model_primitives::performance_attribution::PerformanceAttribution;

use super::mlx_4bit_build::validate_mlx_4bit_artifact;
use super::weight_layout::{Flux2KleinComponentWeightFiles, Flux2KleinWeightLayout};
use super::{
    Flux2KleinPipelineConfig, Flux2KleinSchedulerConfig, Flux2KleinTensorInventory,
    Flux2KleinTextEncoderConfig, Flux2KleinTransformerConfig, Flux2KleinVaeConfig,
};

mod diffusers_bf16;
mod error;
mod provenance;

pub use error::Flux2KleinArtifactError;
pub use provenance::{
    FLUX2_KLEIN_OFFICIAL_MODEL_ID, FLUX2_KLEIN_OFFICIAL_REVISION, FLUX2_KLEIN_PROVIDER_MODEL_ID,
    Flux2KleinArtifactProvenance, Flux2KleinLicense,
};

const MAXIMUM_DOCUMENT_BYTES: u64 = 32 * 1024 * 1024;

/// The parsed configuration of every pipeline component.
pub(super) struct Flux2KleinComponentConfigs {
    pub(super) pipeline: Flux2KleinPipelineConfig,
    pub(super) scheduler: Flux2KleinSchedulerConfig,
    pub(super) text_encoder: Flux2KleinTextEncoderConfig,
    pub(super) transformer: Flux2KleinTransformerConfig,
    pub(super) vae: Flux2KleinVaeConfig,
}

/// One component's weight files and the inventory proven from them.
pub(super) struct Flux2KleinValidatedComponent {
    pub(super) weight_files: Flux2KleinComponentWeightFiles,
    pub(super) inventory: Flux2KleinTensorInventory,
}

/// Everything a layout validator proves, before it becomes the artifact.
pub(super) struct Flux2KleinValidatedParts {
    pub(super) configs: Flux2KleinComponentConfigs,
    pub(super) document_files: BTreeMap<String, ValidatedRequiredFile>,
    pub(super) tokenizer_sidecars: BTreeMap<String, ValidatedRequiredFile>,
    pub(super) text_encoder: Flux2KleinValidatedComponent,
    pub(super) transformer: Flux2KleinValidatedComponent,
    pub(super) vae: Flux2KleinValidatedComponent,
}

#[derive(Debug)]
pub struct Flux2KleinArtifactSpec;

impl DiffusionArtifactSpec for Flux2KleinArtifactSpec {
    type License = Flux2KleinLicense;
    type ExtraMetadata = Flux2KleinWeightLayout;
    type PipelineConfig = Flux2KleinPipelineConfig;
    type SchedulerConfig = Flux2KleinSchedulerConfig;
    type TextEncoderConfig = Flux2KleinTextEncoderConfig;
    type TransformerConfig = Flux2KleinTransformerConfig;
    type VaeConfig = Flux2KleinVaeConfig;
    type TensorInventory = Flux2KleinTensorInventory;
    type ComponentWeights = Flux2KleinComponentWeightFiles;
    type ArtifactError = Flux2KleinArtifactError;

    fn artifact_file_error(file_name: String) -> Self::ArtifactError {
        Flux2KleinArtifactError::ArtifactFile { file_name }
    }
}

impl ComponentShardCount for Flux2KleinComponentWeightFiles {
    fn shard_count(&self) -> usize {
        Self::shard_count(self)
    }
}

/// Descriptor-backed result before the engine takes component ownership.
pub type ValidatedFlux2KleinArtifact = ValidatedDiffusionArtifact<Flux2KleinArtifactSpec>;

/// Exact file owners transferred once to the concrete MLX engine.
pub type Flux2KleinRetainedArtifactFiles =
    RetainedDiffusionArtifactFiles<Flux2KleinComponentWeightFiles>;

#[derive(Debug, Default)]
pub struct Flux2KleinArtifactValidator;

impl Flux2KleinArtifactValidator {
    pub const fn new() -> Self {
        Self
    }

    pub fn validate(
        self,
        model_directory: impl AsRef<Path>,
        provenance: Flux2KleinArtifactProvenance,
    ) -> Result<ValidatedFlux2KleinArtifact, Flux2KleinArtifactError> {
        let mut performance_attribution = PerformanceAttribution::disabled();
        self.validate_with_performance_attribution(
            model_directory,
            provenance,
            &mut performance_attribution,
        )
    }

    pub fn validate_with_performance_attribution(
        self,
        model_directory: impl AsRef<Path>,
        provenance: Flux2KleinArtifactProvenance,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<ValidatedFlux2KleinArtifact, Flux2KleinArtifactError> {
        measure_image_artifact_validation(
            model_directory.as_ref(),
            provenance,
            performance_attribution,
            Flux2KleinArtifactError::ModelDirectoryUnavailable,
            validate_artifact,
        )
    }
}

fn validate_artifact(
    model_directory: &Path,
    provenance: Flux2KleinArtifactProvenance,
) -> Result<ValidatedFlux2KleinArtifact, Flux2KleinArtifactError> {
    let weight_layout = Flux2KleinWeightLayout::detect(model_directory);
    provenance::validate_provenance(&provenance, weight_layout)?;
    let parts = match weight_layout {
        Flux2KleinWeightLayout::DiffusersBf16 => {
            diffusers_bf16::validate_diffusers_bf16_artifact(model_directory)?
        }
        Flux2KleinWeightLayout::MlxAffine4Bit => validate_mlx_4bit_artifact(model_directory)?,
    };
    Ok(ValidatedFlux2KleinArtifact::assemble(
        ValidatedDiffusionArtifactInputs {
            revision: provenance.into_revision(),
            license: Flux2KleinLicense,
            extra_metadata: weight_layout,
            pipeline_config: parts.configs.pipeline,
            scheduler_config: parts.configs.scheduler,
            text_encoder_config: parts.configs.text_encoder,
            text_encoder_inventory: parts.text_encoder.inventory,
            transformer_config: parts.configs.transformer,
            transformer_inventory: parts.transformer.inventory,
            vae_config: parts.configs.vae,
            vae_inventory: parts.vae.inventory,
            document_files: parts.document_files,
            sidecar_files: parts.tokenizer_sidecars,
            text_encoder_weights: parts.text_encoder.weight_files,
            transformer_weights: parts.transformer.weight_files,
            vae_weights: parts.vae.weight_files,
        },
    ))
}

pub(super) fn open_required(
    model_directory: &Path,
    file_name: &str,
) -> Result<ValidatedRequiredFile, Flux2KleinArtifactError> {
    open_required_image_file(model_directory, file_name)
        .map_err(|file_name| Flux2KleinArtifactError::ArtifactFile { file_name })
}

pub(super) fn open_weights(
    model_directory: &Path,
    file_name: &str,
) -> Result<(ValidatedWeightsFile, RawSafetensorsInventory), Flux2KleinArtifactError> {
    open_image_weights_with_inventory(model_directory, file_name)
        .map_err(|file_name| Flux2KleinArtifactError::ArtifactFile { file_name })
}

/// The bytes of one opened document, refusing anything oversized.
pub(super) fn read_required_document(
    file: &ValidatedRequiredFile,
    file_name: &str,
) -> Result<Vec<u8>, Flux2KleinArtifactError> {
    read_bounded_image_document(file, file_name, MAXIMUM_DOCUMENT_BYTES)
        .map_err(|file_name| Flux2KleinArtifactError::ArtifactFile { file_name })
}

pub(super) fn read_named_document(
    files: &BTreeMap<String, ValidatedRequiredFile>,
    file_name: &str,
) -> Result<Vec<u8>, Flux2KleinArtifactError> {
    read_named_image_document(files, file_name, MAXIMUM_DOCUMENT_BYTES)
        .map_err(|file_name| Flux2KleinArtifactError::ArtifactFile { file_name })
}

/// Opens each named file, keyed by its name.
pub(super) fn open_named_files(
    model_directory: &Path,
    file_names: &[&str],
) -> Result<BTreeMap<String, ValidatedRequiredFile>, Flux2KleinArtifactError> {
    open_named_image_files(model_directory, file_names.iter().copied())
        .map_err(|file_name| Flux2KleinArtifactError::ArtifactFile { file_name })
}
