//! What every image family's folder check shares (issue #2473, Step 5): the
//! evidence a verified folder yields, how weight files are sized, which shard
//! paths are safe to follow, and how verified evidence becomes a discovered
//! model. Each family keeps its own documents and geometry rules.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path};

use serde::Deserialize;
use serde::de::DeserializeOwned;

use super::{
    DiscoveredModel, ImageGenerationCapabilities, ModelCapabilities, ModelFamily, ModelLicense,
    bounded_artifact_file, classified_artifacts,
};

/// Trusted shallow evidence reread from one selected image folder.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageDirectoryEvidence {
    pub canonical_model_id: String,
    pub provider_model_id: String,
    pub revision: String,
    pub license: ModelLicense,
    pub capabilities: ImageGenerationCapabilities,
    pub model_size_bytes: u64,
}

/// A verified image folder as a discovered model. It is served under the
/// canonical id its evidence verifies, never the folder's name.
#[must_use]
pub fn discovered_image_model(
    model_directory: &Path,
    model_family: ModelFamily,
    verified_evidence: ImageDirectoryEvidence,
) -> DiscoveredModel {
    DiscoveredModel {
        model_id: verified_evidence.canonical_model_id,
        provider_model_id: Some(verified_evidence.provider_model_id),
        model_family,
        revision: verified_evidence.revision,
        model_directory: model_directory.to_path_buf(),
        capabilities: ModelCapabilities::ImageGeneration(verified_evidence.capabilities),
        license: Some(verified_evidence.license),
        model_size_bytes: verified_evidence.model_size_bytes,
    }
}

/// The size of a weight file that exists and is not empty.
#[must_use]
pub fn nonempty_file_size(weight_path: &Path) -> Option<u64> {
    let weight_metadata = fs::metadata(weight_path).ok()?;
    (weight_metadata.is_file() && weight_metadata.len() > 0).then_some(weight_metadata.len())
}

/// The bytes of tensor data a safetensors file holds after its header, or
/// `None` when the file is unreadable or holds no tensor data.
#[must_use]
pub fn safetensors_payload_size(weight_path: &Path) -> Option<u64> {
    let weight_file_size_bytes = fs::metadata(weight_path).ok()?.len();
    let mut weight_file = File::open(weight_path).ok()?;
    let mut header_length_bytes = [0_u8; 8];
    weight_file.read_exact(&mut header_length_bytes).ok()?;
    let header_size_bytes = u64::from_le_bytes(header_length_bytes);
    weight_file_size_bytes
        .checked_sub(8)
        .and_then(|remaining_bytes| remaining_bytes.checked_sub(header_size_bytes))
        .filter(|payload_size_bytes| *payload_size_bytes > 0)
}

/// Whether a shard path from a weight index stays inside the folder: a
/// relative `.safetensors` path of plain folder names.
#[must_use]
pub fn is_safe_safetensors_path(shard_path: &str) -> bool {
    let shard_file_path = Path::new(shard_path);
    !shard_path.is_empty()
        && !shard_path.contains('\\')
        && !shard_file_path.is_absolute()
        && shard_file_path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
        && shard_file_path
            .extension()
            .and_then(|extension| extension.to_str())
            == Some("safetensors")
}

/// Where a pipeline folder came from: the provider id and revision the
/// library recorded, or the family's provider id and the revision Hugging
/// Face recorded for `model_index.json`. `None` when no immutable revision
/// is on record.
#[must_use]
pub fn pipeline_provenance(
    model_directory: &Path,
    family_provider_model_id: &str,
) -> Option<(String, String)> {
    match classified_artifacts::immutable_model_provenance(model_directory) {
        Some(library_provenance) => Some(library_provenance),
        None => {
            let revision =
                classified_artifacts::immutable_file_revision(model_directory, "model_index.json")?;
            Some((family_provider_model_id.to_owned(), revision))
        }
    }
}

/// The settings of a reviewed flow-match Euler scheduler that differ between
/// image families. Every other setting is the same for all of them.
pub struct FlowMatchSchedulerProfile {
    pub max_image_seq_len: u32,
    pub max_shift: f64,
    pub shift: f64,
    pub shift_terminal: Option<f64>,
}

/// The scheduler settings an image family's `scheduler_config.json` holds.
#[derive(Deserialize)]
struct SchedulerGeometry {
    #[serde(rename = "_class_name")]
    class_name: String,
    base_image_seq_len: u32,
    base_shift: f64,
    invert_sigmas: bool,
    max_image_seq_len: u32,
    max_shift: f64,
    num_train_timesteps: u32,
    shift: f64,
    shift_terminal: Option<f64>,
    stochastic_sampling: bool,
    time_shift_type: String,
    use_beta_sigmas: bool,
    use_dynamic_shifting: bool,
    use_exponential_sigmas: bool,
    use_karras_sigmas: bool,
}

/// Whether the folder's scheduler is the reviewed flow-match Euler scheduler
/// with the family's profile.
#[must_use]
pub fn is_reviewed_flow_match_scheduler(
    model_directory: &Path,
    maximum_document_bytes: u64,
    scheduler_profile: &FlowMatchSchedulerProfile,
) -> bool {
    let Ok(geometry) = bounded_artifact_file::read_json::<SchedulerGeometry>(
        &model_directory.join("scheduler/scheduler_config.json"),
        maximum_document_bytes,
    ) else {
        return false;
    };
    geometry.class_name == "FlowMatchEulerDiscreteScheduler"
        && geometry.base_image_seq_len == 256
        && geometry.base_shift == 0.5
        && !geometry.invert_sigmas
        && geometry.max_image_seq_len == scheduler_profile.max_image_seq_len
        && geometry.max_shift == scheduler_profile.max_shift
        && geometry.num_train_timesteps == 1_000
        && geometry.shift == scheduler_profile.shift
        && geometry.shift_terminal == scheduler_profile.shift_terminal
        && !geometry.stochastic_sampling
        && geometry.time_shift_type == "exponential"
        && !geometry.use_beta_sigmas
        && geometry.use_dynamic_shifting
        && !geometry.use_exponential_sigmas
        && !geometry.use_karras_sigmas
}

#[derive(Deserialize)]
struct PipelineClassHeader {
    #[serde(default, rename = "_class_name")]
    class_name: Option<String>,
}

/// Reads and deserializes `<model_directory>/<relative_path>` within
/// `maximum_document_bytes`, requiring `is_reviewed(&document)` to hold.
pub fn require_reviewed_json_document<Document: DeserializeOwned, Error: Clone>(
    model_directory: &Path,
    relative_path: &str,
    maximum_document_bytes: u64,
    is_reviewed: fn(&Document) -> bool,
    invalid_error: Error,
) -> Result<(), Error> {
    let document: Document = bounded_artifact_file::read_json(
        &model_directory.join(relative_path),
        maximum_document_bytes,
    )
    .map_err(|_| invalid_error.clone())?;
    is_reviewed(&document).then_some(()).ok_or(invalid_error)
}

/// Which of the five shared Diffusers pipeline JSON configurations failed
/// verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiffusionPipelineConfigurationFailure {
    PipelineIndex,
    Transformer,
    TextEncoder,
    Vae,
    Scheduler,
}

/// Pure geometry predicates and scheduler profile for one Diffusers image
/// pipeline directory (`model_index.json`, `transformer/config.json`,
/// `text_encoder/config.json`, `vae/config.json`, and
/// `scheduler/scheduler_config.json`).
pub struct DiffusionPipelineGeometryChecks<
    'profile,
    PipelineIndex,
    TransformerGeometry,
    TextEncoderGeometry,
    VaeGeometry,
> {
    pub maximum_json_bytes: u64,
    pub is_reviewed_pipeline_index: fn(&PipelineIndex) -> bool,
    pub is_reviewed_transformer: fn(&TransformerGeometry) -> bool,
    pub is_reviewed_text_encoder: fn(&TextEncoderGeometry) -> bool,
    pub is_reviewed_vae: fn(&VaeGeometry) -> bool,
    pub scheduler_profile: &'profile FlowMatchSchedulerProfile,
}

/// Maps a [`DiffusionPipelineConfigurationFailure`] to a family-specific error
/// using the five ordered error values (`pipeline_index`, `transformer`,
/// `text_encoder`, `vae`, `scheduler`).
pub fn resolve_diffusion_pipeline_configuration_failure<Error>(
    failure: DiffusionPipelineConfigurationFailure,
    [pipeline_index, transformer, text_encoder, vae, scheduler]: [Error; 5],
) -> Error {
    match failure {
        DiffusionPipelineConfigurationFailure::PipelineIndex => pipeline_index,
        DiffusionPipelineConfigurationFailure::Transformer => transformer,
        DiffusionPipelineConfigurationFailure::TextEncoder => text_encoder,
        DiffusionPipelineConfigurationFailure::Vae => vae,
        DiffusionPipelineConfigurationFailure::Scheduler => scheduler,
    }
}

/// Resolves pipeline provenance and assembles [`ImageDirectoryEvidence`] when
/// an immutable revision is present on record.
#[must_use]
pub fn verified_pipeline_directory_evidence(
    model_directory: &Path,
    canonical_model_id: &str,
    family_provider_model_id: &str,
    license: ModelLicense,
    capabilities: ImageGenerationCapabilities,
    model_size_bytes: u64,
) -> Option<ImageDirectoryEvidence> {
    let (provider_model_id, revision) =
        pipeline_provenance(model_directory, family_provider_model_id)?;
    Some(ImageDirectoryEvidence {
        canonical_model_id: canonical_model_id.to_owned(),
        provider_model_id,
        revision,
        license,
        capabilities,
        model_size_bytes,
    })
}

/// Validates all five standard Diffusers component configurations in fixed
/// diagnostic precedence order.
pub fn verify_diffusion_pipeline_geometries<
    PipelineIndex: DeserializeOwned,
    TransformerGeometry: DeserializeOwned,
    TextEncoderGeometry: DeserializeOwned,
    VaeGeometry: DeserializeOwned,
>(
    model_directory: &Path,
    geometry_checks: &DiffusionPipelineGeometryChecks<
        '_,
        PipelineIndex,
        TransformerGeometry,
        TextEncoderGeometry,
        VaeGeometry,
    >,
) -> Result<(), DiffusionPipelineConfigurationFailure> {
    require_reviewed_json_document(
        model_directory,
        "model_index.json",
        geometry_checks.maximum_json_bytes,
        geometry_checks.is_reviewed_pipeline_index,
        DiffusionPipelineConfigurationFailure::PipelineIndex,
    )?;
    require_reviewed_json_document(
        model_directory,
        "transformer/config.json",
        geometry_checks.maximum_json_bytes,
        geometry_checks.is_reviewed_transformer,
        DiffusionPipelineConfigurationFailure::Transformer,
    )?;
    require_reviewed_json_document(
        model_directory,
        "text_encoder/config.json",
        geometry_checks.maximum_json_bytes,
        geometry_checks.is_reviewed_text_encoder,
        DiffusionPipelineConfigurationFailure::TextEncoder,
    )?;
    require_reviewed_json_document(
        model_directory,
        "vae/config.json",
        geometry_checks.maximum_json_bytes,
        geometry_checks.is_reviewed_vae,
        DiffusionPipelineConfigurationFailure::Vae,
    )?;
    is_reviewed_flow_match_scheduler(
        model_directory,
        geometry_checks.maximum_json_bytes,
        geometry_checks.scheduler_profile,
    )
    .then_some(())
    .ok_or(DiffusionPipelineConfigurationFailure::Scheduler)
}

/// Peeks `_class_name` in `pipeline_index_bytes` before deserializing the family's
/// full pipeline index document and evaluating `matches_reviewed_pipeline`.
pub fn classifies_pipeline_index_with<Index: DeserializeOwned>(
    pipeline_index_bytes: &[u8],
    expected_class_name: &str,
    matches_reviewed_pipeline: fn(&Index) -> bool,
) -> Result<bool, serde_json::Error> {
    let header: PipelineClassHeader = serde_json::from_slice(pipeline_index_bytes)?;
    if header.class_name.as_deref() != Some(expected_class_name) {
        return Ok(false);
    }
    let pipeline_index: Index = serde_json::from_slice(pipeline_index_bytes)?;
    Ok(matches_reviewed_pipeline(&pipeline_index))
}

/// Verifies that every relative path in `required_paths` exists, is non-empty,
/// and does not exceed `maximum_sidecar_bytes`, returning the first failing path.
pub fn require_bounded_nonempty_sidecars<'sidecar>(
    model_directory: &Path,
    required_paths: &[&'sidecar str],
    maximum_sidecar_bytes: u64,
) -> Result<(), &'sidecar str> {
    for &required_path in required_paths {
        bounded_artifact_file::read_bounded_nonempty_file(
            &model_directory.join(required_path),
            maximum_sidecar_bytes,
        )
        .map_err(|_| required_path)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct IndexedSafetensorsMetadata {
    total_size: u64,
}

#[derive(Deserialize)]
struct IndexedSafetensorsDocument {
    metadata: IndexedSafetensorsMetadata,
    weight_map: BTreeMap<String, String>,
}

/// Why an indexed component's `model.safetensors.index.json` or shards failed verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexedSafetensorsMeasurementError {
    InvalidWeightIndex,
    MissingOrInvalidWeightFile,
    SizeOverflow,
}

/// Reads `<component_directory>/model.safetensors.index.json`, checks that every
/// referenced shard stays inside `component_directory` and that summed safetensors
/// payload bytes equal `metadata.total_size`, and returns the total file size on disk.
pub fn measure_indexed_safetensors_component_bytes(
    component_directory: &Path,
    maximum_index_bytes: u64,
) -> Result<u64, IndexedSafetensorsMeasurementError> {
    let index: IndexedSafetensorsDocument = bounded_artifact_file::read_json(
        &component_directory.join("model.safetensors.index.json"),
        maximum_index_bytes,
    )
    .map_err(|_| IndexedSafetensorsMeasurementError::InvalidWeightIndex)?;
    if index.metadata.total_size == 0 {
        return Err(IndexedSafetensorsMeasurementError::InvalidWeightIndex);
    }
    let mut unique_shards = BTreeSet::new();
    for shard_path in index.weight_map.values() {
        if !is_safe_safetensors_path(shard_path) {
            return Err(IndexedSafetensorsMeasurementError::InvalidWeightIndex);
        }
        unique_shards.insert(shard_path.as_str());
    }
    if unique_shards.is_empty() {
        return Err(IndexedSafetensorsMeasurementError::InvalidWeightIndex);
    }
    sum_indexed_shard_bytes(
        component_directory,
        unique_shards,
        index.metadata.total_size,
    )
}

fn sum_indexed_shard_bytes(
    component_directory: &Path,
    unique_shards: BTreeSet<&str>,
    declared_total_payload_bytes: u64,
) -> Result<u64, IndexedSafetensorsMeasurementError> {
    let mut component_file_bytes = 0_u64;
    let mut component_payload_bytes = 0_u64;
    for shard_path in unique_shards {
        let shard_file_path = component_directory.join(shard_path);
        let shard_file_size = nonempty_file_size(&shard_file_path)
            .ok_or(IndexedSafetensorsMeasurementError::MissingOrInvalidWeightFile)?;
        let shard_payload_size = safetensors_payload_size(&shard_file_path)
            .ok_or(IndexedSafetensorsMeasurementError::InvalidWeightIndex)?;
        component_file_bytes = component_file_bytes
            .checked_add(shard_file_size)
            .ok_or(IndexedSafetensorsMeasurementError::SizeOverflow)?;
        component_payload_bytes = component_payload_bytes
            .checked_add(shard_payload_size)
            .ok_or(IndexedSafetensorsMeasurementError::SizeOverflow)?;
    }
    if component_payload_bytes != declared_total_payload_bytes {
        return Err(IndexedSafetensorsMeasurementError::InvalidWeightIndex);
    }
    Ok(component_file_bytes)
}

/// Maps an [`IndexedSafetensorsMeasurementError`] to a family-specific error
/// using the three ordered error values (`invalid_index`, `missing_weight`,
/// `size_overflow`).
pub fn resolve_indexed_safetensors_measurement_error<Error>(
    measurement_error: IndexedSafetensorsMeasurementError,
    [invalid_index, missing_weight, size_overflow]: [Error; 3],
) -> Error {
    match measurement_error {
        IndexedSafetensorsMeasurementError::InvalidWeightIndex => invalid_index,
        IndexedSafetensorsMeasurementError::MissingOrInvalidWeightFile => missing_weight,
        IndexedSafetensorsMeasurementError::SizeOverflow => size_overflow,
    }
}

/// Validates all five standard Diffusers component configurations and maps
/// any failure to the family's five ordered error values (`pipeline_index`,
/// `transformer`, `text_encoder`, `vae`, `scheduler`).
pub fn verify_diffusion_pipeline_geometries_mapped<
    PipelineIndex: DeserializeOwned,
    TransformerGeometry: DeserializeOwned,
    TextEncoderGeometry: DeserializeOwned,
    VaeGeometry: DeserializeOwned,
    Error,
>(
    model_directory: &Path,
    geometry_checks: &DiffusionPipelineGeometryChecks<
        '_,
        PipelineIndex,
        TransformerGeometry,
        TextEncoderGeometry,
        VaeGeometry,
    >,
    configuration_errors: [Error; 5],
) -> Result<(), Error> {
    verify_diffusion_pipeline_geometries(model_directory, geometry_checks).map_err(|failure| {
        resolve_diffusion_pipeline_configuration_failure(failure, configuration_errors)
    })
}

/// Verifies an image model directory and projects it into [`DiscoveredModel`]
/// when valid.
pub fn discover_verified_image_model<Error>(
    model_directory: &Path,
    model_family: ModelFamily,
    verify_model_directory: fn(&Path) -> Result<ImageDirectoryEvidence, Error>,
) -> Option<DiscoveredModel> {
    let verified_evidence = verify_model_directory(model_directory).ok()?;
    Some(discovered_image_model(
        model_directory,
        model_family,
        verified_evidence,
    ))
}

/// Declares the shared Diffusers directory-verification error variants for an
/// image family alongside any family-specific extra variants.
#[macro_export]
macro_rules! define_diffusion_directory_verification_error {
    (
        $(#[$meta:meta])*
        pub enum $error_type:ident ($family_display_name:literal) {
            $(
                $(#[$variant_meta:meta])*
                $variant:ident $( { $($field_name:ident : $field_ty:ty),* $(,)? } )?
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub enum $error_type {
            #[error(
                "{family} pipeline index is missing, malformed, oversized, or unsupported",
                family = $family_display_name
            )]
            InvalidPipelineIndex,
            #[error(
                "{family} transformer configuration does not match the reviewed profile",
                family = $family_display_name
            )]
            InvalidTransformerConfiguration,
            #[error(
                "{family} text encoder configuration does not match the reviewed profile",
                family = $family_display_name
            )]
            InvalidTextEncoderConfiguration,
            #[error(
                "{family} VAE configuration does not match the reviewed profile",
                family = $family_display_name
            )]
            InvalidVaeConfiguration,
            #[error(
                "{family} scheduler configuration does not match the reviewed profile",
                family = $family_display_name
            )]
            InvalidSchedulerConfiguration,
            #[error(
                "{family} {component} weight file is missing, empty, or invalid",
                family = $family_display_name
            )]
            MissingOrInvalidWeightFile { component: &'static str },
            #[error(
                "{family} weight size exceeds the supported integer range",
                family = $family_display_name
            )]
            ModelSizeOverflow,
            #[error(
                "{family} immutable revision evidence is missing",
                family = $family_display_name
            )]
            MissingRevision,
            $(
                $(#[$variant_meta])*
                $variant $( { $($field_name : $field_ty),* } )?,
            )*
        }

        impl $error_type {
            #[must_use]
            pub(crate) fn from_pipeline_configuration_failure(
                failure: $crate::DiffusionPipelineConfigurationFailure,
            ) -> Self {
                $crate::resolve_diffusion_pipeline_configuration_failure(
                    failure,
                    [
                        Self::InvalidPipelineIndex,
                        Self::InvalidTransformerConfiguration,
                        Self::InvalidTextEncoderConfiguration,
                        Self::InvalidVaeConfiguration,
                        Self::InvalidSchedulerConfiguration,
                    ],
                )
            }
        }
    };
}

/// Declares an image family's `discover_*_model` entry point that projects
/// verified directory evidence into [`DiscoveredModel`].
#[macro_export]
macro_rules! define_verified_image_model_discoverer {
    (
        $(#[$meta:meta])*
        pub fn $fn_name:ident (family: $family:expr, verify_fn: $verify_fn:path $(,)?)
    ) => {
        $(#[$meta])*
        pub fn $fn_name(
            model_directory: &std::path::Path,
            _folder_model_id: &str,
        ) -> Option<$crate::DiscoveredModel> {
            $crate::discover_verified_image_model(model_directory, $family, $verify_fn)
        }
    };
}

#[cfg(test)]
#[path = "image_pipeline_folder_tests.rs"]
mod tests;
