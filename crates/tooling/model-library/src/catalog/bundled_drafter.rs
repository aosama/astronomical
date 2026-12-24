//! Which draft model, if any, a model on this Mac carries in its own
//! drafter folder (`drafter`, or `dflash` in community packs), so the Models
//! page can say so before the model loads.
//!
//! The engine decides for real when it loads the model (it also checks that
//! the drafter pairs with the model and that the GPU can run it, and status
//! reports that). This reads only the folder's small `config.json`, with the
//! same two signals the engine reads first: a `dflash_config` (or
//! `speculators_config` with algorithm `dflash`/`dflash2`) and the
//! architecture name, so the label never claims a drafter the engine would
//! not even consider.

use std::path::Path;

use ipc_protocol::{BUNDLED_DRAFTER_FOLDER_NAMES, DraftModelGeneration};

/// A drafter's `config.json` is a few kilobytes; anything larger is not one.
const MAXIMUM_DRAFTER_CONFIGURATION_BYTES: u64 = 64 * 1024;

/// The generation of the DFlash draft model in a model's own drafter
/// folder (or pure-ANE `astronomical-ane-model.json` manifest), tried in the
/// engine's order, or `None` when it has none.
#[must_use]
pub fn bundled_drafter_generation(model_directory: &Path) -> Option<DraftModelGeneration> {
    BUNDLED_DRAFTER_FOLDER_NAMES
        .iter()
        .find_map(|bundled_folder_name| {
            folder_drafter_generation(&model_directory.join(bundled_folder_name))
        })
        .or_else(|| ane_manifest_drafter_generation(model_directory))
}

fn ane_manifest_drafter_generation(model_directory: &Path) -> Option<DraftModelGeneration> {
    let manifest_path = model_directory.join("astronomical-ane-model.json");
    let manifest_bytes = std::fs::metadata(&manifest_path).ok()?.len();
    if manifest_bytes > MAXIMUM_DRAFTER_CONFIGURATION_BYTES {
        return None;
    }
    let manifest_text = std::fs::read_to_string(&manifest_path).ok()?;
    let document: serde_json::Value = serde_json::from_str(&manifest_text).ok()?;
    let drafter_file = document.get("drafter")?.get("drafter_file")?.as_str()?;
    let is_safe_name = !drafter_file.is_empty()
        && !drafter_file.contains('/')
        && !drafter_file.contains('\\')
        && drafter_file != "."
        && drafter_file != "..";
    if is_safe_name && model_directory.join(drafter_file).is_dir() {
        Some(DraftModelGeneration::Dflash2)
    } else {
        None
    }
}

/// The generation of the DFlash drafter in `drafter_directory`, or `None`.
fn folder_drafter_generation(drafter_directory: &Path) -> Option<DraftModelGeneration> {
    let configuration_path = drafter_directory.join("config.json");
    let configuration_bytes = std::fs::metadata(&configuration_path).ok()?.len();
    if configuration_bytes > MAXIMUM_DRAFTER_CONFIGURATION_BYTES {
        return None;
    }
    let configuration_text = std::fs::read_to_string(&configuration_path).ok()?;
    drafter_generation_of_configuration(&configuration_text)
}

/// The generation a drafter `config.json` declares, or `None` when it is not
/// a DFlash drafter.
#[must_use]
pub fn drafter_generation_of_configuration(
    configuration_text: &str,
) -> Option<DraftModelGeneration> {
    let configuration_document: serde_json::Value =
        serde_json::from_str(configuration_text).ok()?;
    if !declares_dflash_configuration(&configuration_document) {
        return None;
    }
    let architectures = configuration_document.get("architectures")?.as_array()?;
    let mut drafter_generation = None;
    for architecture in architectures {
        match architecture.as_str() {
            Some("DFlash2DraftModel") => return Some(DraftModelGeneration::Dflash2),
            Some("DFlashDraftModel") => drafter_generation = Some(DraftModelGeneration::Dflash),
            _ => {}
        }
    }
    drafter_generation
}

fn declares_dflash_configuration(configuration_document: &serde_json::Value) -> bool {
    if configuration_document.get("dflash_config").is_some() {
        return true;
    }
    configuration_document
        .get("speculators_config")
        .and_then(|speculators| speculators.get("algorithm"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|algorithm| matches!(algorithm, "dflash" | "dflash2"))
}

#[cfg(test)]
#[path = "bundled_drafter_tests.rs"]
mod tests;
