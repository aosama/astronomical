//! Small validation helpers shared across every model family artifact validator.

use std::path::Path;

use sha2::{Digest, Sha256};

use crate::ArtifactValidationError;

/// Verifies `model_directory` exists and is a directory before reading any
/// manifest or shard files.
pub fn ensure_model_directory_exists(
    model_directory: &Path,
) -> Result<(), ArtifactValidationError> {
    if !model_directory.is_dir() {
        return Err(ArtifactValidationError::ModelDirectoryNotFound {
            model_directory: model_directory.to_path_buf(),
        });
    }
    Ok(())
}

/// Derives a 12-character hex revision string from the SHA-256 hash of
/// `config.json` bytes so `astro_ssd_prompt_cache` keys invalidate whenever a
/// model's configuration changes.
#[must_use]
pub fn derive_revision_from_config_bytes(config_bytes: &[u8]) -> String {
    let mut sha256_hasher = Sha256::new();
    sha256_hasher.update(config_bytes);
    let config_hash = sha256_hasher.finalize();
    format!(
        "{:012x}",
        u64::from_be_bytes(config_hash[..8].try_into().unwrap_or([0u8; 8]))
    )
}
