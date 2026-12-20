use super::*;

#[tokio::test]
async fn should_reject_invalid_json_before_worker_admission() {
    let application = build_application(ScriptedChatExecutor::new(Vec::new()));

    let http_response = post_response_body(application, r#"{"model":"broken""#).await;

    assert_eq!(http_response.status(), StatusCode::BAD_REQUEST);
    assert_error_code(http_response, "invalid_json").await;
}

#[tokio::test]
async fn should_reject_a_model_that_is_not_loaded() {
    let application = build_application(ScriptedChatExecutor::new(Vec::new()));

    let http_response =
        post_response_body(application, r#"{"model":"another/model","input":"hello"}"#).await;

    assert_eq!(http_response.status(), StatusCode::BAD_REQUEST);
    assert_error_code(http_response, "model_not_found").await;
}

#[tokio::test]
async fn should_reject_stateful_response_storage_before_worker_admission() {
    let application = build_application(ScriptedChatExecutor::new(Vec::new()));

    let http_response = post_response_body(
        application,
        &format!(r#"{{"model":"{MODEL_ID}","input":"hello","store":true}}"#),
    )
    .await;

    assert_eq!(http_response.status(), StatusCode::BAD_REQUEST);
    assert_error_code(http_response, "invalid_request").await;
}

#[tokio::test]
async fn should_return_too_many_requests_when_generation_capacity_is_active() {
    let application = build_application(ScriptedChatExecutor::with_start_error(
        GenerationStartError::CapacityUnavailable,
    ));

    let http_response = post_response(application, false).await;

    assert_eq!(http_response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_error_code(http_response, "server_capacity").await;
}

#[tokio::test]
async fn should_return_payload_too_large_when_a_responses_request_exceeds_the_ipc_frame() {
    let application = build_application(ScriptedChatExecutor::with_start_error(
        GenerationStartError::RequestTooLarge {
            actual_ipc_message_bytes: MAX_IPC_FRAME_BYTES + 1,
            maximum_ipc_message_bytes: MAX_IPC_FRAME_BYTES,
        },
    ));

    let http_response = post_response(application, false).await;

    assert_eq!(http_response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_error_code(http_response, "request_too_large").await;
}

#[tokio::test]
async fn should_explain_why_the_requested_responses_model_could_not_be_loaded() {
    let application = build_application(ScriptedChatExecutor::with_start_error(
        GenerationStartError::ModelLoadFailed {
            model_load_failure_reason: "OptiQ metadata uses unsupported 2-bit quantization"
                .to_owned(),
        },
    ));

    let http_response = post_response(application, false).await;

    assert_eq!(http_response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let response_body = to_bytes(http_response.into_body(), 8 * 1024)
        .await
        .expect("the model-load failure response should be readable");
    let response_text = String::from_utf8(response_body.to_vec())
        .expect("the model-load failure response should contain UTF-8");
    assert!(response_text.contains(r#""code":"model_load_failed""#));
    assert!(response_text.contains(
        r#""message":"the requested model could not be loaded: OptiQ metadata uses unsupported 2-bit quantization""#
    ));
}

#[tokio::test]
async fn should_canonicalize_a_provider_prefixed_model_for_an_idle_worker() {
    let application = build_application_with_discovered_models(
        ScriptedChatExecutor::idle_with_expected_model("requested-model"),
        vec![DiscoveredModel {
            model_id: "requested-model".to_owned(),
            provider_model_id: None,
            model_family: config::QWEN3_5_MODEL_FAMILY,
            revision: "test-revision".to_owned(),
            model_directory: PathBuf::from("/models/requested-model"),
            capabilities: config::ModelCapabilities::Chat(config::ChatModelCapabilities {
                context_window: 2_048,
                max_input_tokens: 1_024,
                max_output_tokens: 128,
                supports_vision: false,
                supports_reasoning: true,
                supports_tool_calls: true,
                reasoning_efforts: Vec::new(),
                default_reasoning_effort: None,
            }),
            license: None,
            model_size_bytes: 0,
        }],
    );

    let http_response = post_response_body(
        application,
        r#"{"model":"mlx-community/requested-model","input":"hello"}"#,
    )
    .await;

    assert_eq!(http_response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_error_code(http_response, "server_capacity").await;
}

async fn post_failed_non_streaming_response(
    reason: ChatGenerationFailureReason,
) -> (StatusCode, serde_json::Value) {
    let application = build_application(ScriptedChatExecutor::new(vec![
        ChatGenerationStreamEvent::Failed { reason },
    ]));
    let http_response = post_response(application, false).await;
    let status = http_response.status();
    let response_body = to_bytes(http_response.into_body(), 16 * 1024)
        .await
        .expect("the error body should be readable");
    let response_document: serde_json::Value =
        serde_json::from_slice(&response_body).expect("the error body should be JSON");
    (status, response_document)
}

#[tokio::test]
async fn should_return_context_length_exceeded_for_a_non_streaming_response() {
    let (status, response_document) =
        post_failed_non_streaming_response(ChatGenerationFailureReason::ContextLengthExceeded {
            actual_total_context_tokens: 262_145,
            maximum_context_tokens: 262_144,
        })
        .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        response_document["error"]["code"],
        "context_length_exceeded"
    );
    assert_eq!(response_document["error"]["param"], "input");
}

#[tokio::test]
async fn should_return_bad_request_for_a_worker_invalid_request_on_non_streaming_response() {
    let (status, response_document) =
        post_failed_non_streaming_response(ChatGenerationFailureReason::InvalidRequest {
            reason: "failed to preprocess attached image: aspect ratio exceeds limit".to_owned(),
        })
        .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(response_document["error"]["type"], "invalid_request_error");
    assert_eq!(response_document["error"]["code"], "chat_invalid_request");
}
