//! Atomic compare-and-swap byte transactions over `config.json`, shared by
//! single-setting mutators (`default_model`, `maximum_mlx_memory`) so legacy v0
//! backup preservation, schema emission, and optimistic concurrency checks live
//! in one place.

use std::path::Path;

use crate::config_document::UserConfigFile;
use crate::config_error::AstronomicalConfigError;
use crate::config_file::{
    parse_and_validate_v1, read_existing_config_file_bytes, validate_user_config_file,
    write_adjacent_schema, write_config_file_bytes_atomically,
};
use crate::duplicate_key_json;
use crate::legacy_config_migration::{
    prepare_legacy_config_migration, preserve_legacy_config_backup,
};

/// Exact before/after bytes for one atomic `config.json` mutation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UserConfigTransaction {
    pub prior_config_bytes: Option<Vec<u8>>,
    pub candidate_config_bytes: Vec<u8>,
}

/// Builds a validated byte transaction without mutating `config.json` on disk.
pub(crate) fn prepare_user_config_transaction(
    state_directory: &Path,
    mutate_user_config: impl FnOnce(&mut UserConfigFile),
) -> Result<UserConfigTransaction, AstronomicalConfigError> {
    let config_file_path = state_directory.join("config.json");
    let prior_config_bytes = read_existing_config_file_bytes(&config_file_path)?;
    let mut candidate_user_config_file = match prior_config_bytes.as_deref() {
        Some(config_file_bytes) => {
            let config_json = duplicate_key_json::parse_json_rejecting_duplicates(
                &config_file_path,
                config_file_bytes,
            )?;
            if config_json.get("schema_version").is_none() {
                prepare_legacy_config_migration(&config_file_path, config_json)?
            } else {
                parse_and_validate_v1(&config_file_path, config_json)?
            }
        }
        None => UserConfigFile::minimal(),
    };
    mutate_user_config(&mut candidate_user_config_file);
    validate_user_config_file(&candidate_user_config_file)?;

    let candidate_config_bytes =
        serde_json::to_vec_pretty(&candidate_user_config_file).map_err(|serialization_error| {
            AstronomicalConfigError::SerializeConfigFile {
                config_file_path,
                source: serialization_error,
            }
        })?;
    Ok(UserConfigTransaction {
        prior_config_bytes,
        candidate_config_bytes,
    })
}

/// Commits a prepared transaction only while the document it read still owns
/// `config.json`.
pub(crate) fn commit_user_config_transaction(
    state_directory: &Path,
    config_transaction: &UserConfigTransaction,
) -> Result<(), AstronomicalConfigError> {
    let config_file_path = state_directory.join("config.json");
    if read_existing_config_file_bytes(&config_file_path)? != config_transaction.prior_config_bytes
    {
        return Err(AstronomicalConfigError::ConfigChangedDuringUpdate);
    }
    if let Some(prior_config_bytes) = config_transaction.prior_config_bytes.as_deref() {
        let prior_config_json = duplicate_key_json::parse_json_rejecting_duplicates(
            &config_file_path,
            prior_config_bytes,
        )?;
        if prior_config_json.get("schema_version").is_none() {
            preserve_legacy_config_backup(&config_file_path, prior_config_bytes)?;
        }
    }
    // The schema precedes the document so every committed config remains locally inspectable.
    write_adjacent_schema(&config_file_path)?;
    write_config_file_bytes_atomically(
        &config_file_path,
        &config_transaction.candidate_config_bytes,
    )
}

#[cfg(test)]
#[path = "config_transaction_tests.rs"]
mod config_transaction_tests;
