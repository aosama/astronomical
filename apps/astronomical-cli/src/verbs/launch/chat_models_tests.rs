//! Which advertised models a harness may launch on, and what each launch
//! learns about them from `/v1/models`.

use serde_json::json;

use super::chat_models_from_models_document;
use crate::verbs::launch::LaunchError;

#[test]
fn should_read_every_limit_and_ability_a_chat_model_advertises() {
    let models_document = json!({"data": [{
        "id": "library-chat-model",
        "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
        "input_modalities": ["text", "image"],
        "supports_reasoning": true,
        "reasoning_efforts": ["off", "low", "high", "xhigh"],
        "default_reasoning_effort": "high",
        "context_window": 262_144,
        "max_input_tokens": 262_143,
        "max_output_tokens": 65_535,
    }]});

    let chat_models =
        chat_models_from_models_document(&models_document, "/v1/responses").expect("a model list");

    assert_eq!(chat_models.len(), 1);
    assert_eq!(chat_models[0].context_window_tokens, Some(262_144));
    assert_eq!(chat_models[0].max_input_tokens, Some(262_143));
    assert_eq!(chat_models[0].max_output_tokens, Some(65_535));
    assert!(chat_models[0].accepts_images);
    assert!(chat_models[0].supports_reasoning);
    assert_eq!(
        chat_models[0].reasoning_efforts,
        vec!["off", "low", "high", "xhigh"]
    );
}

#[test]
fn should_leave_unadvertised_limits_and_abilities_unset() {
    let models_document = json!({"data": [{
        "id": "library-chat-model",
        "supported_endpoints": ["/v1/chat/completions"],
    }]});

    let chat_models = chat_models_from_models_document(&models_document, "/v1/chat/completions")
        .expect("a model list");

    assert_eq!(chat_models[0].context_window_tokens, None);
    assert_eq!(chat_models[0].max_input_tokens, None);
    assert_eq!(chat_models[0].max_output_tokens, None);
    assert!(!chat_models[0].accepts_images);
    assert!(!chat_models[0].supports_reasoning);
    assert!(chat_models[0].reasoning_efforts.is_empty());
}

#[test]
fn should_drop_a_limit_too_large_for_a_token_count() {
    let models_document = json!({"data": [{
        "id": "library-chat-model",
        "supported_endpoints": ["/v1/chat/completions"],
        "max_input_tokens": u64::from(u32::MAX) + 1,
        "max_output_tokens": u32::MAX,
    }]});

    let chat_models = chat_models_from_models_document(&models_document, "/v1/chat/completions")
        .expect("a model list");

    assert_eq!(chat_models[0].max_input_tokens, None);
    assert_eq!(chat_models[0].max_output_tokens, Some(u32::MAX));
}

#[test]
fn should_skip_a_model_that_does_not_serve_the_harness_endpoint() {
    let models_document = json!({"data": [
        {"id": "library-image-model", "supported_endpoints": ["/v1/images/generations"]},
        {"id": "library-chat-model", "supported_endpoints": ["/v1/chat/completions"]},
    ]});

    let chat_models =
        chat_models_from_models_document(&models_document, "/v1/responses").expect("a model list");

    assert!(chat_models.is_empty());
}

#[test]
fn should_refuse_a_document_without_a_model_list() {
    let launch_error =
        chat_models_from_models_document(&json!({"object": "list"}), "/v1/responses")
            .expect_err("no data array");

    assert!(matches!(launch_error, LaunchError::ModelListUnavailable));
}

#[test]
fn should_deduplicate_and_guard_reasoning_efforts_on_supports_reasoning() {
    let models_document = json!({"data": [
        {
            "id": "qwen4-padded-efforts",
            "supported_endpoints": ["/v1/chat/completions"],
            "supports_reasoning": true,
            "reasoning_efforts": [" off ", "low", "low", "", "  ", 42, "high"],
        },
        {
            "id": "non-reasoning-with-bogus-efforts",
            "supported_endpoints": ["/v1/chat/completions"],
            "supports_reasoning": false,
            "reasoning_efforts": ["off", "low", "high", "xhigh"],
        },
    ]});

    let chat_models = chat_models_from_models_document(&models_document, "/v1/chat/completions")
        .expect("a model list");

    assert_eq!(chat_models[0].reasoning_efforts, vec!["off", "low", "high"]);
    assert!(chat_models[1].reasoning_efforts.is_empty());
}
