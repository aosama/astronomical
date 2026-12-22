//! Bounded file opening, safetensors header reading, shard-path validation, and
//! retained file-handle transfer shared by image family artifact validators.
//!
//! Each helper returns the offending artifact-relative `file_name` (or shard
//! name) on error rather than an operating-system path so callers map directly
//! into their family-specific path-free artifact error variants.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

use artifact_validation::{
    RawSafetensorsInventory, RequiredFileProfile, ValidatedRequiredFile, ValidatedWeightsFile,
    read_bounded_required_file_bytes, validate_required_file,
};
use model_discovery::is_safe_safetensors_path;

/// Opens one required file inside `model_directory` without pinning an exact byte size.
pub fn open_required_image_file(
    model_directory: &Path,
    file_name: &str,
) -> Result<ValidatedRequiredFile, String> {
    validate_required_file(
        model_directory,
        &RequiredFileProfile {
            file_name: file_name.to_owned(),
            size_bytes: 0,
        },
    )
    .map_err(|_| file_name.to_owned())
}

/// Opens each named file in order, keying retained handles by their artifact-relative name.
pub fn open_named_image_files<'name>(
    model_directory: &Path,
    file_names: impl IntoIterator<Item = &'name str>,
) -> Result<BTreeMap<String, ValidatedRequiredFile>, String> {
    let mut opened_files = BTreeMap::new();
    for file_name in file_names {
        let opened = open_required_image_file(model_directory, file_name)?;
        opened_files.insert(file_name.to_owned(), opened);
    }
    Ok(opened_files)
}

/// Opens one safetensors weight file and parses its raw header inventory.
pub fn open_image_weights_with_inventory(
    model_directory: &Path,
    file_name: &str,
) -> Result<(ValidatedWeightsFile, RawSafetensorsInventory), String> {
    let weights_file = open_required_image_file(model_directory, file_name)?
        .into_validated_weights_file()
        .map_err(|_| file_name.to_owned())?;
    let raw_inventory = weights_file
        .read_raw_safetensors_inventory()
        .map_err(|_| file_name.to_owned())?;
    Ok((weights_file, raw_inventory))
}

/// Reads at most `maximum_bytes` from an already-opened required document file.
pub fn read_bounded_image_document(
    file: &ValidatedRequiredFile,
    file_name: &str,
    maximum_bytes: u64,
) -> Result<Vec<u8>, String> {
    read_bounded_required_file_bytes(file, maximum_bytes).map_err(|_| file_name.to_owned())
}

/// Looks up `file_name` in `files` and reads at most `maximum_bytes` from it.
pub fn read_named_image_document(
    files: &BTreeMap<String, ValidatedRequiredFile>,
    file_name: &str,
    maximum_bytes: u64,
) -> Result<Vec<u8>, String> {
    let file = files.get(file_name).ok_or_else(|| file_name.to_owned())?;
    read_bounded_image_document(file, file_name, maximum_bytes)
}

/// Converts validated document handles into owned [`File`] handles for the loaded engine.
pub fn transfer_retained_image_documents(
    files: BTreeMap<String, ValidatedRequiredFile>,
) -> Result<BTreeMap<String, File>, String> {
    let mut retained_files = BTreeMap::new();
    for (file_name, required_file) in files {
        let weights_handle = required_file
            .into_validated_weights_file()
            .map_err(|_| file_name.clone())?;
        retained_files.insert(file_name, weights_handle.into_file());
    }
    Ok(retained_files)
}

/// Failure when collecting unique shard file names from a safetensors index `weight_map`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShardMapValidationError {
    EmptyWeightMap,
    UnsafeShardPath(String),
}

/// Validates every shard path in `weight_map` as a relative `.safetensors` path inside
/// the component folder and returns the sorted unique shard file names.
pub fn collect_unique_safe_shard_names(
    weight_map: &BTreeMap<String, String>,
) -> Result<Vec<String>, ShardMapValidationError> {
    let mut unique_shards = BTreeSet::new();
    for shard_file_name in weight_map.values() {
        if !is_safe_safetensors_path(shard_file_name) {
            return Err(ShardMapValidationError::UnsafeShardPath(
                shard_file_name.clone(),
            ));
        }
        unique_shards.insert(shard_file_name.clone());
    }
    if unique_shards.is_empty() {
        return Err(ShardMapValidationError::EmptyWeightMap);
    }
    Ok(unique_shards.into_iter().collect())
}

#[cfg(test)]
#[path = "image_artifact_files_tests.rs"]
mod image_artifact_files_tests;
