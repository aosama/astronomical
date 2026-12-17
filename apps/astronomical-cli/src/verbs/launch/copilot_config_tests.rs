//! What one launched Copilot CLI session is told about the local model.

use super::{
    COPILOT_MODEL_VARIABLE, COPILOT_PROVIDER_BASE_URL_VARIABLE,
    COPILOT_PROVIDER_MAX_OUTPUT_TOKENS_VARIABLE, COPILOT_PROVIDER_MAX_PROMPT_TOKENS_VARIABLE,
    COPILOT_PROVIDER_TYPE_VARIABLE, COPILOT_PROVIDER_VISION_VARIABLE,
    COPILOT_PROVIDER_WIRE_API_VARIABLE, copilot_environment,
};
use crate::verbs::launch::{
    chat_models::InstalledChatModel, session_environment_value as environment_value,
};

fn local_model(
    max_input_tokens: Option<u32>,
    max_output_tokens: Option<u32>,
    accepts_images: bool,
) -> InstalledChatModel {
    InstalledChatModel {
        model_id: "library-chat-model".to_owned(),
        context_window_tokens: Some(262_144),
        max_input_tokens,
        max_output_tokens,
        accepts_images,
        supports_reasoning: true,
        reasoning_efforts: Vec::new(),
    }
}

#[test]
fn should_point_the_session_at_the_loopback_responses_endpoint() {
    let session_environment = copilot_environment(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &local_model(Some(262_143), Some(65_535), true),
    );

    assert_eq!(
        environment_value(&session_environment, COPILOT_PROVIDER_BASE_URL_VARIABLE),
        Some("http://127.0.0.1:6733/v1")
    );
    assert_eq!(
        environment_value(&session_environment, COPILOT_PROVIDER_TYPE_VARIABLE),
        Some("openai")
    );
    assert_eq!(
        environment_value(&session_environment, COPILOT_PROVIDER_WIRE_API_VARIABLE),
        Some("responses")
    );
    assert_eq!(
        environment_value(&session_environment, COPILOT_MODEL_VARIABLE),
        Some("library-chat-model")
    );
}

#[test]
fn should_send_no_api_key_to_the_local_provider() {
    let session_environment = copilot_environment(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &local_model(Some(262_143), Some(65_535), false),
    );

    assert!(environment_value(&session_environment, "COPILOT_PROVIDER_API_KEY").is_none());
    assert!(environment_value(&session_environment, "COPILOT_PROVIDER_BEARER_TOKEN").is_none());
}

#[test]
fn should_declare_the_advertised_prompt_and_reply_limits() {
    let session_environment = copilot_environment(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &local_model(Some(1_048_575), Some(65_535), false),
    );

    assert_eq!(
        environment_value(
            &session_environment,
            COPILOT_PROVIDER_MAX_PROMPT_TOKENS_VARIABLE
        ),
        Some("1048575")
    );
    assert_eq!(
        environment_value(
            &session_environment,
            COPILOT_PROVIDER_MAX_OUTPUT_TOKENS_VARIABLE
        ),
        Some("65535")
    );
}

#[test]
fn should_leave_the_limits_unset_when_the_daemon_advertises_none() {
    let session_environment = copilot_environment(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &local_model(None, None, false),
    );

    assert!(
        environment_value(
            &session_environment,
            COPILOT_PROVIDER_MAX_PROMPT_TOKENS_VARIABLE
        )
        .is_none()
    );
    assert!(
        environment_value(
            &session_environment,
            COPILOT_PROVIDER_MAX_OUTPUT_TOKENS_VARIABLE
        )
        .is_none()
    );
}

#[test]
fn should_say_whether_the_model_reads_pictures() {
    let picture_model_environment = copilot_environment(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &local_model(Some(262_143), Some(65_535), true),
    );
    let text_model_environment = copilot_environment(
        "127.0.0.1:6733".parse().expect("loopback address"),
        &local_model(Some(262_143), Some(65_535), false),
    );

    assert_eq!(
        environment_value(&picture_model_environment, COPILOT_PROVIDER_VISION_VARIABLE),
        Some("true")
    );
    assert_eq!(
        environment_value(&text_model_environment, COPILOT_PROVIDER_VISION_VARIABLE),
        Some("false")
    );
}
