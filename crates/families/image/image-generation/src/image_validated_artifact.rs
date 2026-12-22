//! Descriptor-retaining validated artifact container and retained-file bundle
//! shared across diffusion image families (`flux2-klein`, `qwen-image-21`).

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::marker::PhantomData;
use std::path::Path;

use artifact_validation::ValidatedRequiredFile;
use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};

use crate::image_artifact_files::transfer_retained_image_documents;

/// Component weight containers that expose how many safetensors shards they hold.
pub trait ComponentShardCount {
    fn shard_count(&self) -> usize;
}

/// Family-specific types stored inside [`ValidatedDiffusionArtifact`].
pub trait DiffusionArtifactSpec {
    type License: fmt::Debug;
    type ExtraMetadata: fmt::Debug;
    type PipelineConfig: fmt::Debug;
    type SchedulerConfig: fmt::Debug;
    type TextEncoderConfig: fmt::Debug;
    type TransformerConfig: fmt::Debug;
    type VaeConfig: fmt::Debug;
    type TensorInventory: fmt::Debug;
    type ComponentWeights: fmt::Debug;
    type ArtifactError;

    fn artifact_file_error(file_name: String) -> Self::ArtifactError;
}

/// Named assembly inputs for [`ValidatedDiffusionArtifact::assemble`].
pub struct ValidatedDiffusionArtifactInputs<Spec: DiffusionArtifactSpec> {
    pub revision: String,
    pub license: Spec::License,
    pub extra_metadata: Spec::ExtraMetadata,
    pub pipeline_config: Spec::PipelineConfig,
    pub scheduler_config: Spec::SchedulerConfig,
    pub text_encoder_config: Spec::TextEncoderConfig,
    pub text_encoder_inventory: Spec::TensorInventory,
    pub transformer_config: Spec::TransformerConfig,
    pub transformer_inventory: Spec::TensorInventory,
    pub vae_config: Spec::VaeConfig,
    pub vae_inventory: Spec::TensorInventory,
    pub document_files: BTreeMap<String, ValidatedRequiredFile>,
    pub sidecar_files: BTreeMap<String, ValidatedRequiredFile>,
    pub text_encoder_weights: Spec::ComponentWeights,
    pub transformer_weights: Spec::ComponentWeights,
    pub vae_weights: Spec::ComponentWeights,
}

/// Validated three-component diffusion artifact holding checked configurations,
/// tensor inventories, and retained file descriptors before MLX engine takeover.
pub struct ValidatedDiffusionArtifact<Spec: DiffusionArtifactSpec> {
    revision: String,
    license: Spec::License,
    extra_metadata: Spec::ExtraMetadata,
    pipeline_config: Spec::PipelineConfig,
    scheduler_config: Spec::SchedulerConfig,
    text_encoder_config: Spec::TextEncoderConfig,
    text_encoder_inventory: Spec::TensorInventory,
    transformer_config: Spec::TransformerConfig,
    transformer_inventory: Spec::TensorInventory,
    vae_config: Spec::VaeConfig,
    vae_inventory: Spec::TensorInventory,
    document_files: BTreeMap<String, ValidatedRequiredFile>,
    sidecar_files: BTreeMap<String, ValidatedRequiredFile>,
    text_encoder_weights: Spec::ComponentWeights,
    transformer_weights: Spec::ComponentWeights,
    vae_weights: Spec::ComponentWeights,
}

impl<Spec: DiffusionArtifactSpec> fmt::Debug for ValidatedDiffusionArtifact<Spec> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ValidatedDiffusionArtifact")
            .field("revision", &self.revision)
            .field("license", &self.license)
            .field("extra_metadata", &self.extra_metadata)
            .field("pipeline_config", &self.pipeline_config)
            .field("scheduler_config", &self.scheduler_config)
            .field("text_encoder_config", &self.text_encoder_config)
            .field("text_encoder_inventory", &self.text_encoder_inventory)
            .field("transformer_config", &self.transformer_config)
            .field("transformer_inventory", &self.transformer_inventory)
            .field("vae_config", &self.vae_config)
            .field("vae_inventory", &self.vae_inventory)
            .field("document_files", &self.document_files)
            .field("sidecar_files", &self.sidecar_files)
            .field("text_encoder_weights", &self.text_encoder_weights)
            .field("transformer_weights", &self.transformer_weights)
            .field("vae_weights", &self.vae_weights)
            .finish()
    }
}

impl<Spec: DiffusionArtifactSpec> ValidatedDiffusionArtifact<Spec> {
    #[must_use]
    pub fn assemble(artifact_inputs: ValidatedDiffusionArtifactInputs<Spec>) -> Self {
        Self {
            revision: artifact_inputs.revision,
            license: artifact_inputs.license,
            extra_metadata: artifact_inputs.extra_metadata,
            pipeline_config: artifact_inputs.pipeline_config,
            scheduler_config: artifact_inputs.scheduler_config,
            text_encoder_config: artifact_inputs.text_encoder_config,
            text_encoder_inventory: artifact_inputs.text_encoder_inventory,
            transformer_config: artifact_inputs.transformer_config,
            transformer_inventory: artifact_inputs.transformer_inventory,
            vae_config: artifact_inputs.vae_config,
            vae_inventory: artifact_inputs.vae_inventory,
            document_files: artifact_inputs.document_files,
            sidecar_files: artifact_inputs.sidecar_files,
            text_encoder_weights: artifact_inputs.text_encoder_weights,
            transformer_weights: artifact_inputs.transformer_weights,
            vae_weights: artifact_inputs.vae_weights,
        }
    }

    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    #[must_use]
    pub const fn weight_layout(&self) -> Spec::ExtraMetadata
    where
        Spec::ExtraMetadata: Copy,
    {
        self.extra_metadata
    }

    #[must_use]
    pub const fn license(&self) -> &Spec::License {
        &self.license
    }

    #[must_use]
    pub const fn pipeline_config(&self) -> &Spec::PipelineConfig {
        &self.pipeline_config
    }

    #[must_use]
    pub const fn scheduler_config(&self) -> &Spec::SchedulerConfig {
        &self.scheduler_config
    }

    #[must_use]
    pub const fn text_encoder_config(&self) -> &Spec::TextEncoderConfig {
        &self.text_encoder_config
    }

    #[must_use]
    pub const fn text_encoder_inventory(&self) -> &Spec::TensorInventory {
        &self.text_encoder_inventory
    }

    #[must_use]
    pub const fn transformer_config(&self) -> &Spec::TransformerConfig {
        &self.transformer_config
    }

    #[must_use]
    pub const fn transformer_inventory(&self) -> &Spec::TensorInventory {
        &self.transformer_inventory
    }

    #[must_use]
    pub const fn vae_config(&self) -> &Spec::VaeConfig {
        &self.vae_config
    }

    #[must_use]
    pub const fn vae_inventory(&self) -> &Spec::TensorInventory {
        &self.vae_inventory
    }

    #[must_use]
    pub fn text_shard_count(&self) -> usize
    where
        Spec::ComponentWeights: ComponentShardCount,
    {
        self.text_encoder_weights.shard_count()
    }

    pub fn into_retained_files(
        self,
    ) -> Result<RetainedDiffusionArtifactFiles<Spec::ComponentWeights>, Spec::ArtifactError> {
        let document_files = transfer_retained_image_documents(self.document_files)
            .map_err(Spec::artifact_file_error)?;
        let sidecar_files = transfer_retained_image_documents(self.sidecar_files)
            .map_err(Spec::artifact_file_error)?;
        Ok(RetainedDiffusionArtifactFiles {
            document_files,
            sidecar_files,
            text_encoder_weights: self.text_encoder_weights,
            transformer_weights: self.transformer_weights,
            vae_weights: self.vae_weights,
        })
    }
}

/// Exact file owners transferred once from artifact validation to the MLX engine.
#[derive(Debug)]
pub struct RetainedDiffusionArtifactFiles<ComponentWeights> {
    document_files: BTreeMap<String, File>,
    sidecar_files: BTreeMap<String, File>,
    text_encoder_weights: ComponentWeights,
    transformer_weights: ComponentWeights,
    vae_weights: ComponentWeights,
}

impl<ComponentWeights> RetainedDiffusionArtifactFiles<ComponentWeights> {
    #[must_use]
    pub const fn document_files(&self) -> &BTreeMap<String, File> {
        &self.document_files
    }

    #[must_use]
    pub const fn tokenizer_sidecars(&self) -> &BTreeMap<String, File> {
        &self.sidecar_files
    }

    #[must_use]
    pub const fn processor_sidecars(&self) -> &BTreeMap<String, File> {
        &self.sidecar_files
    }

    #[must_use]
    pub const fn text_encoder_weights(&self) -> &ComponentWeights {
        &self.text_encoder_weights
    }

    #[must_use]
    pub const fn transformer_weights(&self) -> &ComponentWeights {
        &self.transformer_weights
    }

    #[must_use]
    pub const fn vae_weights(&self) -> &ComponentWeights {
        &self.vae_weights
    }

    #[must_use]
    pub const fn text_encoder(&self) -> &ComponentWeights {
        &self.text_encoder_weights
    }

    #[must_use]
    pub const fn transformer(&self) -> &ComponentWeights {
        &self.transformer_weights
    }

    #[must_use]
    pub const fn vae(&self) -> &ComponentWeights {
        &self.vae_weights
    }

    #[must_use]
    pub fn into_weight_files(self) -> (ComponentWeights, ComponentWeights, ComponentWeights) {
        (
            self.text_encoder_weights,
            self.transformer_weights,
            self.vae_weights,
        )
    }
}

/// Family-specific validation hook behind [`DiffusionArtifactValidator`].
pub trait DiffusionArtifactValidation {
    type Spec: DiffusionArtifactSpec;
    type Provenance;

    fn missing_directory_error() -> <Self::Spec as DiffusionArtifactSpec>::ArtifactError;

    fn validate_directory(
        model_directory: &Path,
        provenance: Self::Provenance,
    ) -> Result<
        ValidatedDiffusionArtifact<Self::Spec>,
        <Self::Spec as DiffusionArtifactSpec>::ArtifactError,
    >;
}

/// Shared artifact-validator entry point for diffusion image families.
pub struct DiffusionArtifactValidator<Validation>(PhantomData<fn() -> Validation>);

impl<Validation> fmt::Debug for DiffusionArtifactValidator<Validation> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("DiffusionArtifactValidator")
    }
}

impl<Validation> Default for DiffusionArtifactValidator<Validation> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Validation> DiffusionArtifactValidator<Validation> {
    #[must_use]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<Validation: DiffusionArtifactValidation> DiffusionArtifactValidator<Validation> {
    pub fn validate(
        self,
        model_directory: impl AsRef<Path>,
        provenance: Validation::Provenance,
    ) -> Result<
        ValidatedDiffusionArtifact<Validation::Spec>,
        <Validation::Spec as DiffusionArtifactSpec>::ArtifactError,
    > {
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
        provenance: Validation::Provenance,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<
        ValidatedDiffusionArtifact<Validation::Spec>,
        <Validation::Spec as DiffusionArtifactSpec>::ArtifactError,
    > {
        measure_image_artifact_validation(
            model_directory.as_ref(),
            provenance,
            performance_attribution,
            Validation::missing_directory_error(),
            Validation::validate_directory,
        )
    }
}

/// Measures artifact validation under `performance_attribution` after confirming
/// `model_directory` exists as a directory.
pub fn measure_image_artifact_validation<Provenance, ValidatedArtifact, ArtifactError>(
    model_directory: &Path,
    provenance: Provenance,
    performance_attribution: &mut PerformanceAttribution,
    missing_directory_error: ArtifactError,
    validate_directory: fn(&Path, Provenance) -> Result<ValidatedArtifact, ArtifactError>,
) -> Result<ValidatedArtifact, ArtifactError> {
    performance_attribution.measure_operation(
        PerformanceOperation::ArtifactValidation,
        |_measurement| {
            if !model_directory.is_dir() {
                return Err(missing_directory_error);
            }
            validate_directory(model_directory, provenance)
        },
    )
}

/// Declares the shared artifact-validation error variants for an image family
/// alongside any family-specific variants.
#[macro_export]
macro_rules! define_image_artifact_error {
    (
        $(#[$meta:meta])*
        pub enum $error_type:ident (
            family: $family_display_name:literal,
            config_error: $config_error:ty,
            tensor_dtype_message: $tensor_dtype_message:literal
        ) {
            $(
                $(#[$variant_meta:meta])*
                $variant:ident
                $( ( $( $(#[$tuple_field_meta:meta])* $tuple_field_ty:ty ),* $(,)? ) )?
                $( { $( $(#[$named_field_meta:meta])* $named_field_name:ident : $named_field_ty:ty ),* $(,)? } )?
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, thiserror::Error)]
        pub enum $error_type {
            #[error("{family} artifact directory is unavailable", family = $family_display_name)]
            ModelDirectoryUnavailable,
            #[error(
                "unsupported {family} model, revision, or license provenance",
                family = $family_display_name
            )]
            UnsupportedProvenance {
                model_id: String,
                revision: String,
                license_identifier: String,
            },
            #[error(
                "required {family} artifact file '{file_name}' is unavailable or invalid",
                family = $family_display_name
            )]
            ArtifactFile { file_name: String },
            #[error("{family} configuration is incompatible", family = $family_display_name)]
            Configuration(#[from] $config_error),
            #[error($tensor_dtype_message)]
            TensorDtype {
                component: &'static str,
                tensor_name: String,
            },
            #[error(
                "{family} {component} tensor '{tensor_name}' shape does not match model configuration",
                family = $family_display_name
            )]
            TensorShape {
                component: &'static str,
                tensor_name: String,
            },
            #[error(
                "{family} {component} tensor inventory is missing '{tensor_name}'",
                family = $family_display_name
            )]
            MissingTensor {
                component: &'static str,
                tensor_name: String,
            },
            #[error(
                "{family} {component} tensor inventory contains unsupported '{tensor_name}'",
                family = $family_display_name
            )]
            UnsupportedTensor {
                component: &'static str,
                tensor_name: String,
            },
            $(
                $(#[$variant_meta])*
                $variant
                $( ( $( $(#[$tuple_field_meta])* $tuple_field_ty ),* ) )?
                $( { $( $(#[$named_field_meta])* $named_field_name : $named_field_ty ),* } )?,
            )*
        }
    };
}

/// Declares a family's [`DiffusionArtifactValidation`] adapter type and
/// [`DiffusionArtifactValidator`] alias.
#[macro_export]
macro_rules! define_diffusion_artifact_validator {
    (
        validation: $validation:ident,
        validator: $validator:ident,
        spec: $spec:ty,
        provenance: $provenance:ty,
        validated: $validated:ty,
        error: $error:ty,
        validate_fn: $validate_fn:path $(,)?
    ) => {
        #[derive(Debug)]
        pub struct $validation;

        impl $crate::image_validated_artifact::DiffusionArtifactValidation for $validation {
            type Spec = $spec;
            type Provenance = $provenance;

            fn missing_directory_error() -> $error {
                <$error>::ModelDirectoryUnavailable
            }

            fn validate_directory(
                model_directory: &std::path::Path,
                provenance: $provenance,
            ) -> Result<$validated, $error> {
                $validate_fn(model_directory, provenance)
            }
        }

        pub type $validator =
            $crate::image_validated_artifact::DiffusionArtifactValidator<$validation>;
    };
}

#[cfg(test)]
#[path = "image_validated_artifact_tests.rs"]
mod image_validated_artifact_tests;
