//! How discovery recognizes a pre-compiled pure-ANE Ternary-Bonsai folder.

use std::{fs, path::Path};

use crate::{
    ChatModelCapabilities, DiscoveredModel, ModelCapabilities, ModelFamily, ModelFamilyDescription,
    ModelKind, provenance_or_config_revision,
};

use super::manifest::{BONSAI_ANE_MANIFEST_FILE_NAME, BonsaiAneManifest};

/// The family name discovery and the worker share.
pub const BONSAI_ANE_MODEL_FAMILY: ModelFamily = ModelFamily::named("bonsai_ane");

/// How discovery recognizes and reads a pre-compiled pure-ANE Ternary-Bonsai
/// folder. Marker-file recognition runs before `config.json` `model_type`, so
/// a packaged bundle keeps its original `config.json` without colliding with
/// MLX `prism_hadamard_qwen35`; marking the root keeps discovery from
/// descending into `.mlmodelc` subdirectories.
pub const BONSAI_ANE_FAMILY_DESCRIPTION: ModelFamilyDescription =
    ModelFamilyDescription::recognized_by_marker_file(
        BONSAI_ANE_MODEL_FAMILY,
        ModelKind::Chat,
        recognizes_bonsai_ane_directory,
        discover_bonsai_ane_model,
    )
    .also_marks_pipeline_root(recognizes_bonsai_ane_directory);

/// True when `model_directory` holds `astronomical-ane-model.json`.
#[must_use]
pub fn recognizes_bonsai_ane_directory(model_directory: &Path) -> bool {
    model_directory
        .join(BONSAI_ANE_MANIFEST_FILE_NAME)
        .is_file()
}

/// Stable revision string for a pure-ANE Bonsai bundle, matching discovery so
/// `astro_ssd_prompt_cache` namespaces isolate every published bundle update.
#[must_use]
pub fn bundle_revision(model_directory: &Path) -> String {
    let manifest_bytes =
        fs::read(model_directory.join(BONSAI_ANE_MANIFEST_FILE_NAME)).unwrap_or_default();
    provenance_or_config_revision(model_directory, &manifest_bytes).1
}

/// Projects a pre-compiled pure-ANE Ternary-Bonsai folder into the neutral
/// discovery contract.
pub fn discover_bonsai_ane_model(
    model_directory: &Path,
    model_id: &str,
) -> Option<DiscoveredModel> {
    let manifest = BonsaiAneManifest::read_from_directory(model_directory).ok()?;
    if !has_required_bundle_artifacts(model_directory, &manifest) {
        return None;
    }
    let manifest_bytes = fs::read(model_directory.join(BONSAI_ANE_MANIFEST_FILE_NAME)).ok()?;
    let (provider_model_id, revision) =
        provenance_or_config_revision(model_directory, &manifest_bytes);
    let context_window = u32::try_from(manifest.context_slots).ok()?;
    let capabilities = bonsai_ane_capabilities(context_window, manifest.vision.is_some());
    let model_size_bytes = bundle_size_bytes(model_directory, &manifest);
    Some(DiscoveredModel {
        model_id: model_id.to_owned(),
        model_family: BONSAI_ANE_MODEL_FAMILY,
        provider_model_id,
        revision,
        model_directory: model_directory.to_path_buf(),
        capabilities,
        license: None,
        model_size_bytes,
    })
}

fn has_required_bundle_artifacts(model_directory: &Path, manifest: &BonsaiAneManifest) -> bool {
    if !model_directory.join("tokenizer.json").is_file()
        || !model_directory.join(&manifest.embed_tokens_file).is_file()
        || !model_directory.join(&manifest.output_head_file).is_dir()
    {
        return false;
    }
    if let Some(lm_head_file) = &manifest.lm_head_file
        && !model_directory.join(lm_head_file).is_file()
    {
        return false;
    }
    if !manifest
        .chunks
        .iter()
        .all(|chunk| model_directory.join(&chunk.file_name).is_dir())
    {
        return false;
    }
    has_optional_modal_and_drafter_artifacts(model_directory, manifest)
}

fn has_optional_modal_and_drafter_artifacts(
    model_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> bool {
    if let Some(vision) = &manifest.vision
        && (!model_directory.join(&vision.vision_tower_file).is_dir()
            || !model_directory.join(&vision.pos_embed_file).is_file())
    {
        return false;
    }
    if let Some(drafter) = &manifest.drafter {
        if !model_directory.join(&drafter.drafter_file).is_dir() {
            return false;
        }
        if let Some(codebooks_file) = &drafter.selector_codebooks_file
            && !model_directory.join(codebooks_file).is_file()
        {
            return false;
        }
    }
    true
}

fn bonsai_ane_capabilities(context_window: u32, supports_vision: bool) -> ModelCapabilities {
    let max_input_tokens = context_window.saturating_sub(1);
    // Reserve a quarter of the fixed ANE context window for default replies
    // (capped to u16::MAX so IPC/request output limits stay representable),
    // leaving three quarters for prompts when callers omit max_tokens.
    let max_output_tokens = (context_window / 4)
        .max(1)
        .min(max_input_tokens)
        .min(u32::from(u16::MAX));
    ModelCapabilities::Chat(ChatModelCapabilities {
        context_window,
        max_input_tokens,
        max_output_tokens,
        supports_vision,
        supports_reasoning: true,
        supports_tool_calls: true,
        reasoning_efforts: Vec::new(),
        default_reasoning_effort: None,
    })
}

/// Total on-disk bytes of the bundle's pre-compiled `.mlmodelc` directories
/// and packed embedding lexicon.
#[must_use]
pub fn bundle_size_bytes(model_directory: &Path, manifest: &BonsaiAneManifest) -> u64 {
    let mut total_bytes = file_or_tree_bytes(&model_directory.join(&manifest.embed_tokens_file));
    total_bytes += file_or_tree_bytes(&model_directory.join(&manifest.output_head_file));
    if let Some(lm_head_file) = &manifest.lm_head_file {
        total_bytes += file_or_tree_bytes(&model_directory.join(lm_head_file));
    }
    for chunk in &manifest.chunks {
        total_bytes += file_or_tree_bytes(&model_directory.join(&chunk.file_name));
    }
    if let Some(vision) = &manifest.vision {
        total_bytes += file_or_tree_bytes(&model_directory.join(&vision.vision_tower_file));
        total_bytes += file_or_tree_bytes(&model_directory.join(&vision.pos_embed_file));
    }
    if let Some(drafter) = &manifest.drafter {
        total_bytes += file_or_tree_bytes(&model_directory.join(&drafter.drafter_file));
        if let Some(codebooks_file) = &drafter.selector_codebooks_file {
            total_bytes += file_or_tree_bytes(&model_directory.join(codebooks_file));
        }
    }
    total_bytes
}

fn file_or_tree_bytes(path: &Path) -> u64 {
    let Ok(metadata) = fs::metadata(path) else {
        return 0;
    };
    if metadata.is_file() {
        return metadata.len();
    }
    if !metadata.is_dir() {
        return 0;
    }
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total_bytes = 0_u64;
    for entry in entries.flatten() {
        total_bytes += file_or_tree_bytes(&entry.path());
    }
    total_bytes
}

#[cfg(test)]
#[path = "family_description_tests.rs"]
mod tests;
