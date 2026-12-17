//! What one launched Pi session is told about the local model.

use std::{ffi::OsString, fs};

use super::{
    PI_PROVIDER_EXTENSION_SOURCE, PI_PROVIDER_ID, pi_leading_arguments, pi_provider_extension_file,
    pi_provider_settings,
};
use crate::verbs::launch::chat_models::InstalledChatModel;

fn picture_reading_model() -> InstalledChatModel {
    InstalledChatModel {
        model_id: "library-chat-model".to_owned(),
        context_window_tokens: Some(262_144),
        max_input_tokens: Some(262_143),
        max_output_tokens: Some(65_535),
        accepts_images: true,
        supports_reasoning: true,
        reasoning_efforts: Vec::new(),
    }
}

#[test]
fn should_point_the_provider_at_the_loopback_chat_completions_endpoint() {
    let provider_settings = pi_provider_settings(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &picture_reading_model(),
    );

    assert_eq!(provider_settings["id"], PI_PROVIDER_ID);
    let provider_config = &provider_settings["config"];
    assert_eq!(provider_config["baseUrl"], "http://127.0.0.1:6733/v1");
    assert_eq!(provider_config["api"], "openai-completions");
    assert_eq!(provider_config["models"][0]["id"], "library-chat-model");
}

#[test]
fn should_turn_off_the_request_shapes_the_endpoint_refuses() {
    let provider_settings = pi_provider_settings(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &picture_reading_model(),
    );

    let compatibility = &provider_settings["config"]["compat"];
    assert_eq!(compatibility["supportsStore"], false);
    assert_eq!(compatibility["supportsStrictMode"], false);
    assert_eq!(compatibility["supportsDeveloperRole"], false);
}

#[test]
fn should_describe_the_models_window_reply_limit_pictures_and_thinking() {
    let provider_settings = pi_provider_settings(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &picture_reading_model(),
    );

    let model_settings = &provider_settings["config"]["models"][0];
    assert_eq!(model_settings["contextWindow"], 262_144);
    assert_eq!(model_settings["maxTokens"], 65_535);
    assert_eq!(model_settings["reasoning"], true);
    assert_eq!(
        model_settings["input"],
        serde_json::json!(["text", "image"])
    );
}

#[test]
fn should_leave_unadvertised_limits_to_pis_defaults() {
    let provider_settings = pi_provider_settings(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &InstalledChatModel::text_model("library-chat-model", None),
    );

    let model_settings = &provider_settings["config"]["models"][0];
    assert!(model_settings.get("contextWindow").is_none());
    assert!(model_settings.get("maxTokens").is_none());
    assert_eq!(model_settings["input"], serde_json::json!(["text"]));
}

#[test]
fn should_load_the_extension_and_select_the_model_before_the_persons_arguments() {
    let leading_arguments = pi_leading_arguments(
        "/tmp/astronomical-pi-provider/astronomical_pi_provider.js",
        &picture_reading_model(),
    );

    assert_eq!(
        leading_arguments,
        [
            "--extension",
            "/tmp/astronomical-pi-provider/astronomical_pi_provider.js",
            "--provider",
            "astronomical-session",
            "--model",
            "library-chat-model",
        ]
        .map(OsString::from)
    );
}

#[test]
fn should_write_the_extension_that_registers_the_provider() {
    let extension_path = pi_provider_extension_file().expect("the extension file");

    let extension_source = fs::read_to_string(&extension_path).expect("readable extension");
    assert_eq!(extension_source, PI_PROVIDER_EXTENSION_SOURCE);
    assert!(extension_source.contains("ASTRONOMICAL_PI_PROVIDER"));
    let extension_directory = std::path::Path::new(&extension_path)
        .parent()
        .expect("the extension folder");
    fs::remove_dir_all(extension_directory).expect("remove the test's extension folder");
}
