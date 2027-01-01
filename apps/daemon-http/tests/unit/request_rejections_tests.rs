use axum::{body::to_bytes, http::StatusCode, response::Response};
use serde::Deserialize;

use daemon_http::GenerationStartError;
use daemon_http::rest::shared::request_rejections::{
    generation_start_error_response, generation_start_error_response_with_transport_limit,
    invalid_request_response, parse_json_request_or_reject,
    portable_budget_or_invalid_request_response, request_identifier_exhausted_response,
    request_too_large_response, worker_unavailable_response,
};

#[derive(Debug, Deserialize, Eq, PartialEq)]
struct SampleJsonPayload {
    model: String,
}

async fn response_error_json(response: Response) -> serde_json::Value {
    let body_bytes = to_bytes(response.into_body(), 16 * 1024)
        .await
        .expect("error response body reads");
    serde_json::from_slice(&body_bytes).expect("OpenAI error JSON parses")
}

#[test]
fn should_parse_valid_json_payloads_and_reject_empty_or_malformed_bodies_with_http_400() {
    let parsed_payload: SampleJsonPayload =
        parse_json_request_or_reject(br#"{"model":"qwen"}"#).expect("valid JSON");
    assert_eq!(
        parsed_payload,
        SampleJsonPayload {
            model: "qwen".to_owned()
        }
    );

    assert_eq!(
        parse_json_request_or_reject::<SampleJsonPayload>(b"")
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        parse_json_request_or_reject::<SampleJsonPayload>(b"{bad")
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn should_populate_openai_error_code_and_parameter_in_invalid_and_budget_rejections() {
    let invalid_model = invalid_request_response("unknown model", Some("model"), "model_not_found");
    assert_eq!(invalid_model.status(), StatusCode::BAD_REQUEST);
    let invalid_model_json = response_error_json(invalid_model).await;
    assert_eq!(invalid_model_json["error"]["code"], "model_not_found");
    assert_eq!(invalid_model_json["error"]["param"], "model");

    let budget_overflow = portable_budget_or_invalid_request_response("too big".to_owned(), true);
    assert_eq!(budget_overflow.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let budget_overflow_json = response_error_json(budget_overflow).await;
    assert_eq!(budget_overflow_json["error"]["code"], "request_too_large");

    let contract_error =
        portable_budget_or_invalid_request_response("missing prompt".to_owned(), false);
    assert_eq!(contract_error.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn should_map_every_generation_start_failure_and_availability_guard_to_its_http_status() {
    assert_eq!(
        generation_start_error_response(GenerationStartError::CapacityUnavailable).status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        generation_start_error_response(GenerationStartError::ModelLoadFailed {
            model_load_failure_reason: "corrupted safetensors".to_owned(),
        })
        .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        generation_start_error_response_with_transport_limit(
            GenerationStartError::RequestTooLarge {
                actual_ipc_message_bytes: 5_000,
                maximum_ipc_message_bytes: 4_096,
            },
            |actual, maximum| request_too_large_response(format!("{actual} > {maximum}")),
        )
        .status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert_eq!(
        generation_start_error_response(GenerationStartError::WorkerUnavailable).status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        worker_unavailable_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        request_identifier_exhausted_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}
