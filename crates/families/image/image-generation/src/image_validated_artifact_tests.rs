use std::collections::BTreeMap;
use std::path::Path;

use model_primitives::performance_attribution::PerformanceAttribution;

use super::{
    ComponentShardCount, DiffusionArtifactSpec, ValidatedDiffusionArtifact,
    ValidatedDiffusionArtifactInputs, measure_image_artifact_validation,
};

#[derive(Debug, Eq, PartialEq)]
struct SampleShardWeights(usize);

impl ComponentShardCount for SampleShardWeights {
    fn shard_count(&self) -> usize {
        self.0
    }
}

#[derive(Debug)]
struct SampleArtifactSpec;

impl DiffusionArtifactSpec for SampleArtifactSpec {
    type License = &'static str;
    type ExtraMetadata = u8;
    type PipelineConfig = &'static str;
    type SchedulerConfig = &'static str;
    type TextEncoderConfig = &'static str;
    type TransformerConfig = &'static str;
    type VaeConfig = &'static str;
    type TensorInventory = usize;
    type ComponentWeights = SampleShardWeights;
    type ArtifactError = String;

    fn artifact_file_error(file_name: String) -> Self::ArtifactError {
        format!("file error: {file_name}")
    }
}

fn validate_existing_directory(
    _model_directory: &Path,
    provenance_revision: &'static str,
) -> Result<&'static str, &'static str> {
    Ok(provenance_revision)
}

#[test]
fn should_assemble_validated_diffusion_artifact_and_transfer_retained_weight_owners() {
    let validated_artifact = ValidatedDiffusionArtifact::<SampleArtifactSpec>::assemble(
        ValidatedDiffusionArtifactInputs {
            revision: "abc123".to_owned(),
            license: "apache-2.0",
            extra_metadata: 4,
            pipeline_config: "pipeline",
            scheduler_config: "scheduler",
            text_encoder_config: "text",
            text_encoder_inventory: 10,
            transformer_config: "transformer",
            transformer_inventory: 20,
            vae_config: "vae",
            vae_inventory: 30,
            document_files: BTreeMap::new(),
            sidecar_files: BTreeMap::new(),
            text_encoder_weights: SampleShardWeights(2),
            transformer_weights: SampleShardWeights(1),
            vae_weights: SampleShardWeights(1),
        },
    );

    assert_eq!(validated_artifact.revision(), "abc123");
    assert_eq!(validated_artifact.weight_layout(), 4);
    assert_eq!(validated_artifact.text_shard_count(), 2);
    assert_eq!(*validated_artifact.transformer_inventory(), 20);

    let retained_files = validated_artifact
        .into_retained_files()
        .expect("empty document maps transfer cleanly");
    assert!(retained_files.document_files().is_empty());
    assert!(retained_files.tokenizer_sidecars().is_empty());
    assert!(retained_files.processor_sidecars().is_empty());
    assert_eq!(
        retained_files.into_weight_files(),
        (
            SampleShardWeights(2),
            SampleShardWeights(1),
            SampleShardWeights(1),
        )
    );
}

#[test]
fn should_reject_missing_directory_and_pass_existing_directory_in_validation_wrapper() {
    let temporary_directory = tempfile::tempdir().expect("temporary directory");
    let mut attribution = PerformanceAttribution::disabled();

    let accepted_revision = measure_image_artifact_validation(
        temporary_directory.path(),
        "rev-1",
        &mut attribution,
        "missing-directory",
        validate_existing_directory,
    );
    assert_eq!(accepted_revision, Ok("rev-1"));

    let missing_directory = temporary_directory.path().join("absent");
    let rejected = measure_image_artifact_validation(
        &missing_directory,
        "rev-1",
        &mut attribution,
        "missing-directory",
        validate_existing_directory,
    );
    assert_eq!(rejected, Err("missing-directory"));
}
