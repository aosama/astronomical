//! Derives a privacy-safe identity from one validated semantic configuration document.

use std::path::Path;

use sha2::{Digest, Sha256};

use crate::AstronomicalConfigError;
use crate::config_document::UserConfigFile;

pub(crate) fn configuration_generation(
    config_file_path: &Path,
    user_config_file: &UserConfigFile,
) -> Result<String, AstronomicalConfigError> {
    // The menu_bar section only changes what the menu-bar agent draws; no worker reads it. A
    // reload that sees a new generation and no field it recognizes replaces the worker, which
    // unloads the person's model, so the section is left out of the identity: writing it, even
    // an explicit default, must never cost a model load.
    // The skill section is the daemon's alone for the same reason: it edits
    // requests and checks for a newer skill without any worker taking part.
    // The retired sharing section is ignored everywhere, so a config.json
    // that still carries one keeps the identity of the same file without it.
    let mut worker_relevant_config_file = UserConfigFile {
        menu_bar: None,
        skill: None,
        _retired_sharing_section: None,
        ..user_config_file.clone()
    };
    // An explicit default and a missing key resolve to the same seconds. The
    // reload comparison only notices a change in that resolved number, so a
    // digest that still sees the key replaces the worker and unloads the model.
    omit_idle_unload_when_it_is_the_resolved_default(&mut worker_relevant_config_file);
    // Hash the typed document so JSON whitespace and member order cannot create a false reload.
    let canonical_config_bytes =
        serde_json::to_vec(&worker_relevant_config_file).map_err(|source| {
            AstronomicalConfigError::SerializeConfigFile {
                config_file_path: config_file_path.to_path_buf(),
                source,
            }
        })?;
    let digest = Sha256::digest(canonical_config_bytes);
    Ok(lowercase_hex::encode_lowercase_hex(&digest))
}

/// `None` and `Some(60)` are the same serving configuration. Leaving `Some(60)`
/// in the hashed document makes Observatory's save of an unchanged default
/// look like a new configuration.
fn omit_idle_unload_when_it_is_the_resolved_default(config_file: &mut UserConfigFile) {
    let resolved_idle_unload_seconds = config_file
        .runtime
        .idle_model_unload_seconds
        .unwrap_or(crate::DEFAULT_IDLE_MODEL_UNLOAD_SECONDS);
    if resolved_idle_unload_seconds == crate::DEFAULT_IDLE_MODEL_UNLOAD_SECONDS {
        config_file.runtime.idle_model_unload_seconds = None;
    }
}
