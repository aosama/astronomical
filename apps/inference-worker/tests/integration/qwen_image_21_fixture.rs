//! Complete shallow Qwen-Image-2.1 fixture used to prove the worker's selected-directory trust
//! boundary. The documents mirror what `verify_qwen_image_21_model_directory` accepts, with
//! placeholder weights whose bytes never matter to the factory's CPU-side checks.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use test_harness::fixtures::image_pipeline_fixture::{
    QWEN_IMAGE_21_REVIEWED_REVISION, write_json, write_qwen_image_21_executable_artifact,
    write_qwen_image_21_revision,
};

pub(super) const CANONICAL_MODEL_ID: &str = "Qwen-Image-2.1-MLX-4bit";
pub(super) const REVIEWED_REVISION: &str = QWEN_IMAGE_21_REVIEWED_REVISION;

pub(super) fn write_executable_artifact(model_directory: &Path) {
    write_qwen_image_21_executable_artifact(model_directory, 11, 17, 23);
}

pub(super) fn write_revision(model_directory: &Path, revision: &str) {
    write_qwen_image_21_revision(model_directory, revision);
}

/// Mutates one transformer field so exact-directory verification no longer accepts the artifact
/// while the revision provenance stays intact.
pub(super) fn mutate_profile(model_directory: &Path) {
    let config_path = model_directory.join("transformer/config.json");
    let config_bytes = fs::read(&config_path).expect("transformer config should be readable");
    let mut config_document: Value =
        serde_json::from_slice(&config_bytes).expect("transformer config should parse");
    config_document["num_layers"] = json!(31);
    write_json(&config_path, config_document);
}

/// Removes the VAE weights so the component inventory no longer matches the reviewed profile.
pub(super) fn remove_component(model_directory: &Path) {
    fs::remove_file(model_directory.join("vae/model.safetensors"))
        .expect("the VAE weights should be removed");
}
