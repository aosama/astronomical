use std::{fs, path::PathBuf};

#[allow(dead_code)]
pub(crate) fn isolated_development_home_from_user_config() -> tempfile::TempDir {
    let development_config = config::AstronomicalConfig::load_from_development_location()
        .expect("Development configuration should load for isolated acceptance");
    let isolated_development_home =
        tempfile::tempdir().expect("isolated Development home should be created");
    let isolated_state_directory = isolated_development_home.path().join(".astronomical-dev");
    fs::create_dir_all(&isolated_state_directory)
        .expect("isolated Development state should be created");
    fs::copy(
        development_config.instance_paths().config_file_path(),
        isolated_state_directory.join("config.json"),
    )
    .expect("Development config should copy into isolated acceptance state");
    isolated_development_home
}

#[allow(dead_code)]
pub(crate) fn isolated_development_home_serving_models_from(
    serving_model_directory: &std::path::Path,
) -> tempfile::TempDir {
    let isolated_development_home = isolated_development_home_from_user_config();
    let isolated_config_path = isolated_development_home
        .path()
        .join(".astronomical-dev")
        .join("config.json");
    let mut isolated_config: serde_json::Value = serde_json::from_slice(
        &fs::read(&isolated_config_path).expect("isolated Development config should be readable"),
    )
    .expect("isolated Development config should be JSON");
    let model_directories = isolated_config
        .as_object_mut()
        .expect("Development config should be a JSON object")
        .entry("runtime")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .expect("Development config runtime should be a JSON object")
        .entry("model_directories")
        .or_insert_with(|| serde_json::json!([]))
        .as_array_mut()
        .expect("Development model_directories should be a JSON array");
    let serving_model_directory_text = serving_model_directory.to_string_lossy().into_owned();
    if !model_directories.iter().any(|listed_directory| {
        listed_directory.as_str() == Some(serving_model_directory_text.as_str())
    }) {
        model_directories.push(serde_json::Value::String(serving_model_directory_text));
    }
    fs::write(
        &isolated_config_path,
        serde_json::to_vec_pretty(&isolated_config)
            .expect("isolated Development config should serialize"),
    )
    .expect("isolated Development config should be written");
    isolated_development_home
}

#[allow(dead_code)]
pub(crate) fn discovered_model_artifact(
    model_id: &str,
    model_directory: &std::path::Path,
    max_output_tokens: u32,
) -> config::DiscoveredModel {
    const CONTEXT_WINDOW: u32 = 262_144;
    config::DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::QWEN3_5_MODEL_FAMILY,
        revision: "local-model-artifact-test".to_owned(),
        model_directory: model_directory.to_path_buf(),
        capabilities: config::ModelCapabilities::Chat(config::ChatModelCapabilities {
            context_window: CONTEXT_WINDOW,
            max_input_tokens: CONTEXT_WINDOW.saturating_sub(1),
            max_output_tokens,
            supports_vision: true,
            supports_reasoning: true,
            supports_tool_calls: true,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        }),
        license: None,
        model_size_bytes: 0,
    }
}

#[allow(dead_code)]
pub(crate) fn discovered_embedding_model_artifact(
    model_id: &str,
    model_directory: &std::path::Path,
    vector_width: u32,
    max_input_tokens: u32,
) -> config::DiscoveredModel {
    config::DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::MODERNBERT_MODEL_FAMILY,
        revision: "local-model-artifact-test".to_owned(),
        model_directory: model_directory.to_path_buf(),
        capabilities: config::ModelCapabilities::Embeddings(config::EmbeddingModelCapabilities {
            vector_width,
            max_input_tokens,
        }),
        license: None,
        model_size_bytes: 0,
    }
}

#[allow(dead_code)]
pub(crate) fn chat_capabilities(
    discovered_model: &config::DiscoveredModel,
) -> Option<&config::ChatModelCapabilities> {
    match &discovered_model.capabilities {
        config::ModelCapabilities::Chat(chat_capabilities) => Some(chat_capabilities),
        config::ModelCapabilities::ImageGeneration(_)
        | config::ModelCapabilities::Embeddings(_)
        | config::ModelCapabilities::Decisions(_)
        | config::ModelCapabilities::Speech(_)
        | config::ModelCapabilities::Transcription(_) => None,
    }
}

#[allow(dead_code)]
pub(crate) fn configured_discovered_models() -> Vec<config::DiscoveredModel> {
    let astronomical_config = config::AstronomicalConfig::load_from_development_location().expect(
        "the Development Astronomical configuration should load for installed-model lookup",
    );
    config::discover_models(astronomical_config.model_directories())
        .expect("configured model-directory discovery should complete")
        .into_iter()
        .flat_map(|configured_model_directory_scan| {
            configured_model_directory_scan.discovered_models
        })
        .collect()
}

#[allow(dead_code)]
pub(crate) fn configured_model_directory_roots() -> Vec<PathBuf> {
    let astronomical_config = config::AstronomicalConfig::load_from_development_location()
        .expect("the Development Astronomical configuration should load for model-directory roots");
    astronomical_config.model_directories().to_vec()
}

pub(crate) fn configured_installed_model_directory_by_id(model_id: &str) -> PathBuf {
    let astronomical_config = config::AstronomicalConfig::load_from_development_location().expect(
        "the Development Astronomical configuration should load for installed-model lookup",
    );
    match astronomical_config.find_configured_model_directory_by_id(model_id) {
        Ok(Some(model_directory)) => model_directory,
        Ok(None) => panic!(
            "the Development Astronomical configuration model_directories should discover model ID {model_id}"
        ),
        Err(_) => first_configured_model_directory_by_id(&astronomical_config, model_id)
            .unwrap_or_else(|| {
                panic!(
                    "the Development Astronomical configuration model_directories should discover model ID {model_id}"
                )
            }),
    }
}

fn first_configured_model_directory_by_id(
    astronomical_config: &config::AstronomicalConfig,
    model_id: &str,
) -> Option<PathBuf> {
    for model_root in astronomical_config.model_directories() {
        if !model_root.is_dir() {
            continue;
        }
        let direct_child = model_root.join(model_id);
        if direct_child.is_dir() {
            return Some(direct_child);
        }
        let Ok(root_entries) = fs::read_dir(model_root) else {
            continue;
        };
        for root_entry in root_entries.flatten() {
            let organization_directory = root_entry.path();
            if !organization_directory.is_dir() {
                continue;
            }
            let named_model_directory = organization_directory.join(model_id);
            if named_model_directory.is_dir() {
                return Some(named_model_directory);
            }
        }
    }
    None
}
