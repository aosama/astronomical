//! Shared SafeTensors inventory accounting and source-handoff helpers reused
//! across Qwen-family validated artifacts without duplicating lookup or
//! transfer code.

use std::collections::{BTreeMap, HashMap};

#[cfg(feature = "direct-mlx")]
use artifact_validation::ValidatedStoredTensorRange;
use artifact_validation::{
    ArtifactValidationError, TensorInventory, TensorSemanticRole, TensorSourceId,
    ValidatedSafetensorsSource, ValidatedWeightsFile,
};

/// Sums validated payload bytes across every tensor matching `semantic_role`
/// and passing `include_tensor`. Returns `None` if a source was already taken
/// or a header omits a declared tensor.
#[must_use]
pub fn payload_bytes_for_role(
    tensor_inventory: &TensorInventory,
    safetensors_sources: &HashMap<TensorSourceId, ValidatedSafetensorsSource>,
    semantic_role: TensorSemanticRole,
    include_tensor: impl Fn(&str) -> bool,
) -> Option<u64> {
    let mut role_payload_bytes = 0_u64;
    for tensor_location in tensor_inventory.locations() {
        if tensor_location.semantic_role() != semantic_role
            || !include_tensor(tensor_location.canonical_name())
        {
            continue;
        }
        let tensor_payload_bytes = safetensors_sources
            .get(&tensor_location.source_id())?
            .stored_tensor_payload_bytes(tensor_location.stored_name())?;
        role_payload_bytes = role_payload_bytes.saturating_add(tensor_payload_bytes);
    }
    Some(role_payload_bytes)
}

/// Resolves the validated byte range of one canonical tensor and its owning
/// source so later readers can slice out ranges without reopening paths.
#[cfg(feature = "direct-mlx")]
pub fn tensor_file_range<'sources>(
    tensor_inventory: &TensorInventory,
    safetensors_sources: &'sources HashMap<TensorSourceId, ValidatedSafetensorsSource>,
    canonical_name: &str,
) -> Option<(
    ValidatedStoredTensorRange<'sources>,
    &'sources ValidatedSafetensorsSource,
)> {
    let tensor_location = tensor_inventory.location(canonical_name)?;
    let safetensors_source = safetensors_sources.get(&tensor_location.source_id())?;
    let tensor_file_range =
        safetensors_source.stored_tensor_file_range(tensor_location.stored_name())?;
    Some((tensor_file_range, safetensors_source))
}

/// Resolves each requested file name to its opaque validated source ID.
pub fn source_ids_for_file_names(
    source_id_by_file_name: &BTreeMap<String, TensorSourceId>,
    file_names: &[String],
) -> Result<Vec<TensorSourceId>, ArtifactValidationError> {
    file_names
        .iter()
        .map(|file_name| source_id_for_file_name(source_id_by_file_name, file_name))
        .collect()
}

/// Resolves one file name to its opaque validated source ID.
pub fn source_id_for_file_name(
    source_id_by_file_name: &BTreeMap<String, TensorSourceId>,
    file_name: &str,
) -> Result<TensorSourceId, ArtifactValidationError> {
    source_id_by_file_name
        .get(file_name)
        .copied()
        .ok_or_else(|| ArtifactValidationError::ProfileMissingRequiredFile {
            file_name: file_name.to_owned(),
        })
}

/// Transfers ownership of each requested SafeTensors source exactly once.
pub fn take_safetensors_sources(
    safetensors_sources: &mut HashMap<TensorSourceId, ValidatedSafetensorsSource>,
    source_id_by_file_name: &BTreeMap<String, TensorSourceId>,
    source_ids: &[TensorSourceId],
) -> Result<Vec<ValidatedWeightsFile>, ArtifactValidationError> {
    source_ids
        .iter()
        .map(|source_id| {
            take_safetensors_source(safetensors_sources, source_id_by_file_name, *source_id)
        })
        .collect()
}

/// Transfers ownership of one SafeTensors source without reopening its path.
pub fn take_safetensors_source(
    safetensors_sources: &mut HashMap<TensorSourceId, ValidatedSafetensorsSource>,
    source_id_by_file_name: &BTreeMap<String, TensorSourceId>,
    source_id: TensorSourceId,
) -> Result<ValidatedWeightsFile, ArtifactValidationError> {
    let source = safetensors_sources.remove(&source_id).ok_or_else(|| {
        let file_name = source_id_by_file_name
            .iter()
            .find_map(|(file_name, candidate_source_id)| {
                (*candidate_source_id == source_id).then(|| file_name.clone())
            })
            .unwrap_or_else(|| "unresolved SafeTensors source".to_owned());
        ArtifactValidationError::ProfileMissingRequiredFile { file_name }
    })?;
    source.into_validated_weights_file()
}
