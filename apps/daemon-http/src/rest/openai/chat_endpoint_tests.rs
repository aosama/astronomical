//! Beside-source coverage for the pure chat-endpoint rejection mappings:
//! the generation-start error to HTTP response mapping and the validation
//! error to HTTP status split. The endpoint orchestration itself runs under
//! the daemon integration journeys.

use axum::http::StatusCode;

use super::{chat_validation_rejection_response, split_chat_request};
use crate::GenerationStartError;
use crate::rest::openai::chat_generation_admission::generation_start_rejection_response;
use rest_contract::{OpenAiChatCompletionRequest, OpenAiChatCompletionValidationError};

fn shakespeare_chat_request(extra_fields: &str) -> OpenAiChatCompletionRequest {
    let request_json = format!(
        r#"{{"model":"local-model","messages":[{{"role":"user","content":"Shall I compare thee to a summer's day?"}}]{extra_fields}}}"#
    );
    serde_json::from_str(&request_json).expect("the Shakespeare chat request should parse")
}

#[test]
fn should_map_capacity_unavailability_to_http_429() {
    let response = generation_start_rejection_response(GenerationStartError::CapacityUnavailable);

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[test]
fn should_map_model_load_failure_to_http_503() {
    let response = generation_start_rejection_response(GenerationStartError::ModelLoadFailed {
        model_load_failure_reason: "the quantized pack is unreadable".to_owned(),
    });

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[test]
fn should_map_oversized_requests_to_http_413() {
    let response = generation_start_rejection_response(GenerationStartError::RequestTooLarge {
        actual_ipc_message_bytes: 1_048_576,
        maximum_ipc_message_bytes: 262_144,
    });

    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[test]
fn should_map_worker_unavailability_to_http_503() {
    let response = generation_start_rejection_response(GenerationStartError::WorkerUnavailable);

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[test]
fn should_map_portable_budget_rejections_to_http_413() {
    let response =
        chat_validation_rejection_response(OpenAiChatCompletionValidationError::ImageTooLarge {
            actual_bytes: 3000,
            maximum_bytes: 2000,
            excess_bytes: 1000,
        });

    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[test]
fn should_map_standard_validation_rejections_to_http_400() {
    let response =
        chat_validation_rejection_response(OpenAiChatCompletionValidationError::EmptyMessages);

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn should_split_a_streamed_request_into_parts_and_usage_preferences() {
    let chat_completion_request =
        shakespeare_chat_request(r#","stream":true,"stream_options":{"include_usage":true}"#);

    let (request_parts, reply_plan) =
        split_chat_request(chat_completion_request).expect("the request should be valid");

    assert_eq!(request_parts.model, "local-model");
    assert!(reply_plan.should_stream_response);
    assert!(reply_plan.includes_usage);
}

#[test]
fn should_split_a_plain_request_into_a_non_streaming_reply_without_usage() {
    let chat_completion_request = shakespeare_chat_request("");

    let (_request_parts, reply_plan) =
        split_chat_request(chat_completion_request).expect("the request should be valid");

    assert!(!reply_plan.should_stream_response);
    assert!(!reply_plan.includes_usage);
    assert!(!reply_plan.reasoning_excluded);
    assert!(reply_plan.structured_output.is_none());
}

#[test]
fn should_refuse_to_split_a_request_without_messages() {
    let chat_completion_request: OpenAiChatCompletionRequest =
        serde_json::from_str(r#"{"model":"local-model","messages":[]}"#)
            .expect("an empty message list should still parse");

    let split_outcome = split_chat_request(chat_completion_request);

    assert!(matches!(
        split_outcome,
        Err(OpenAiChatCompletionValidationError::EmptyMessages)
    ));
}

#[tokio::test(start_paused = true)]
async fn should_emit_sse_keep_alive_comments_while_waiting_for_slow_prefill_or_compilation() {
    use futures_util::StreamExt;

    use crate::ChatGenerationStreamEvent;
    use crate::rest::openai::chat_stream::OpenAiChatStreamEncoder;
    use crate::rest::sse_keep_alive::SSE_KEEP_ALIVE_INTERVAL_SECONDS;

    let (stream_sender, stream_receiver) = tokio::sync::mpsc::channel(8);
    let response = super::create_streaming_response(
        stream_receiver,
        OpenAiChatStreamEncoder::new(
            1,
            "chatcmpl-keepalive-1".to_owned(),
            1_700_000_000,
            "Ternary-Bonsai-2-2B-ANE".to_owned(),
            false,
            false,
        ),
    );
    let mut data_stream = response.into_body().into_data_stream();
    let initial_bytes = data_stream
        .next()
        .await
        .expect("initial role chunk should exist")
        .expect("initial role chunk should read");
    let initial_text =
        String::from_utf8(initial_bytes.to_vec()).expect("initial chunk should be UTF-8");
    assert!(initial_text.contains("\"role\":\"assistant\""));

    tokio::time::advance(std::time::Duration::from_secs(
        SSE_KEEP_ALIVE_INTERVAL_SECONDS + 1,
    ))
    .await;
    let keep_alive_bytes = data_stream
        .next()
        .await
        .expect("keep-alive chunk should arrive during silent prefill")
        .expect("keep-alive chunk should read");
    let keep_alive_text =
        String::from_utf8(keep_alive_bytes.to_vec()).expect("keep-alive chunk should be UTF-8");
    assert!(
        keep_alive_text.starts_with(": keep-alive"),
        "expected SSE keep-alive comment, got: {keep_alive_text:?}"
    );

    stream_sender
        .send(ChatGenerationStreamEvent::TextFragment("ok".to_owned()))
        .await
        .expect("text fragment should send");
    drop(stream_sender);
}
