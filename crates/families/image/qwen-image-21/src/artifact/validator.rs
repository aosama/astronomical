//! The validator itself: provenance, file opening, config parsing and the per-component weight
//! checks, run in a fixed order so the first rejected stage decides the error.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use artifact_validation::{RawSafetensorsInventory, ValidatedRequiredFile, ValidatedWeightsFile};
use image_generation::image_artifact_files::{
    open_image_weights_with_inventory, read_named_image_document,
};
use image_generation::image_validated_artifact::{
    ValidatedDiffusionArtifactInputs, measure_image_artifact_validation,
};
use model_primitives::performance_attribution::PerformanceAttribution;

use super::component_validation::{
    open_document_files, open_processor_sidecars, parse_component_configs,
    validate_text_encoder_component, validate_transformer_component, validate_vae_component,
};
use super::{
    QWEN_IMAGE_21_LICENSE_IDENTIFIER, QWEN_IMAGE_21_OFFICIAL_MODEL_ID,
    QWEN_IMAGE_21_PROVIDER_MODEL_ID, QwenImage21ArtifactError, QwenImage21ArtifactProvenance,
    QwenImage21License, ValidatedQwenImage21Artifact,
};
use crate::inventory::QwenImage21TensorInventory;

const MAXIMUM_DOCUMENT_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Debug, Default)]
pub struct QwenImage21ArtifactValidator;

impl QwenImage21ArtifactValidator {
    pub const fn new() -> Self {
        Self
    }

    pub fn validate(
        self,
        model_directory: impl AsRef<Path>,
        provenance: QwenImage21ArtifactProvenance,
    ) -> Result<ValidatedQwenImage21Artifact, QwenImage21ArtifactError> {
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
        provenance: QwenImage21ArtifactProvenance,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<ValidatedQwenImage21Artifact, QwenImage21ArtifactError> {
        measure_image_artifact_validation(
            model_directory.as_ref(),
            provenance,
            performance_attribution,
            QwenImage21ArtifactError::ModelDirectoryUnavailable,
            validate_qwen_image_21_artifact,
        )
    }
}

fn validate_qwen_image_21_artifact(
    model_directory: &Path,
    provenance: QwenImage21ArtifactProvenance,
) -> Result<ValidatedQwenImage21Artifact, QwenImage21ArtifactError> {
    validate_provenance(&provenance)?;

    let document_files = open_document_files(model_directory)?;
    let configs = parse_component_configs(&document_files)?;
    let processor_sidecars = open_processor_sidecars(model_directory)?;

    let (text_encoder, text_encoder_inventory) =
        validate_text_encoder_component(model_directory, &document_files, &configs.text_encoder)?;
    let (transformer, transformer_inventory) =
        validate_transformer_component(model_directory, &document_files, &configs.transformer)?;
    let (vae, vae_inventory) =
        validate_vae_component(model_directory, &document_files, &configs.vae)?;

    Ok(ValidatedQwenImage21Artifact::assemble(
        ValidatedDiffusionArtifactInputs {
            revision: provenance.revision().to_owned(),
            license: QwenImage21License,
            extra_metadata: (),
            pipeline_config: configs.pipeline,
            scheduler_config: configs.scheduler,
            text_encoder_config: configs.text_encoder,
            text_encoder_inventory,
            transformer_config: configs.transformer,
            transformer_inventory,
            vae_config: configs.vae,
            vae_inventory,
            document_files,
            sidecar_files: processor_sidecars,
            text_encoder_weights: text_encoder,
            transformer_weights: transformer,
            vae_weights: vae,
        },
    ))
}

#[derive(Debug, Deserialize)]
struct ShardIndexMetadataDocument {
    total_size: u64,
}

#[derive(Debug, Deserialize)]
struct ShardIndexDocument {
    metadata: ShardIndexMetadataDocument,
    weight_map: BTreeMap<String, String>,
}

/// Index bookkeeping: single reviewed shard, and `total_size` must equal the physical payload
/// the raw inventory already measured against the retained file.
fn validate_shard_index(
    component: &'static str,
    index_bytes: &[u8],
    actual_payload_bytes: u64,
) -> Result<(), QwenImage21ArtifactError> {
    let document: ShardIndexDocument = serde_json::from_slice(index_bytes)
        .map_err(|source| QwenImage21ArtifactError::MalformedShardIndex { component, source })?;
    if let Some((tensor_name, shard_file_name)) = document
        .weight_map
        .iter()
        .find(|(_, shard_file_name)| shard_file_name.as_str() != "model.safetensors")
    {
        return Err(QwenImage21ArtifactError::UnexpectedShardName {
            component,
            tensor_name: tensor_name.clone(),
            shard_file_name: shard_file_name.clone(),
        });
    }
    if document.metadata.total_size != actual_payload_bytes {
        return Err(QwenImage21ArtifactError::ShardIndexTotalSizeMismatch {
            component,
            declared_bytes: document.metadata.total_size,
            actual_bytes: actual_payload_bytes,
        });
    }
    Ok(())
}

pub(super) fn validate_weight_component(
    component: &'static str,
    weights_file_name: &str,
    index_file_name: &str,
    model_directory: &Path,
    document_files: &BTreeMap<String, ValidatedRequiredFile>,
    validate_inventory: impl FnOnce(
        RawSafetensorsInventory,
    ) -> Result<QwenImage21TensorInventory, QwenImage21ArtifactError>,
) -> Result<(ValidatedWeightsFile, QwenImage21TensorInventory), QwenImage21ArtifactError> {
    let index_bytes = read_document(document_files, index_file_name)?;
    let (weights, raw_inventory) =
        open_image_weights_with_inventory(model_directory, weights_file_name)
            .map_err(|file_name| QwenImage21ArtifactError::ArtifactFile { file_name })?;
    let inventory = validate_inventory(raw_inventory)?;
    validate_shard_index(component, &index_bytes, inventory.payload_bytes())?;
    Ok((weights, inventory))
}

fn validate_provenance(
    provenance: &QwenImage21ArtifactProvenance,
) -> Result<(), QwenImage21ArtifactError> {
    // Architecture files and exact tensor profiles prove the reviewed package. Provenance only
    // has to name that family, record an immutable revision, and keep the research license.
    if provenance.matches_published_build(
        QWEN_IMAGE_21_OFFICIAL_MODEL_ID,
        QWEN_IMAGE_21_PROVIDER_MODEL_ID,
        QWEN_IMAGE_21_LICENSE_IDENTIFIER,
    ) {
        return Ok(());
    }
    Err(QwenImage21ArtifactError::UnsupportedProvenance {
        model_id: provenance.model_id().to_owned(),
        revision: provenance.revision().to_owned(),
        license_identifier: provenance.license_identifier().to_owned(),
    })
}

pub(super) fn read_document(
    files: &BTreeMap<String, ValidatedRequiredFile>,
    file_name: &str,
) -> Result<Vec<u8>, QwenImage21ArtifactError> {
    read_named_image_document(files, file_name, MAXIMUM_DOCUMENT_BYTES)
        .map_err(|file_name| QwenImage21ArtifactError::ArtifactFile { file_name })
}
