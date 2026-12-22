//! Shared HTTP request rejections, JSON parsing, request-ID allocation, and
//! worker-ready model lookup across the daemon's serving endpoints.
//!
//! Each serving surface refuses a request for the same pre-worker reasons
//! (malformed JSON, an unavailable worker, an exhausted request-ID counter, a
//! full queue, or a model that failed to load), and clients receive one
//! consistent OpenAI-compatible error envelope whichever endpoint they called.

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::de::DeserializeOwned;

use crate::GenerationStartError;
use crate::application::{ApplicationState, allocate_chat_request_id};

pub(crate) fn invalid_request_response(
    message: impl Into<String>,
    parameter: Option<&str>,
    code: &str,
) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(rest_contract::OpenAiErrorResponse::invalid_request(
            message,
            parameter,
            Some(code),
        )),
    )
        .into_response()
}

/// Renders a contract validation failure as HTTP 413 (`request_too_large`) when
/// it exceeds a portable payload budget, or HTTP 400 (`invalid_request`) otherwise.
pub(crate) fn portable_budget_or_invalid_request_response(
    message: String,
    is_request_too_large: bool,
) -> Response {
    let (status, error_code) = if is_request_too_large {
        (StatusCode::PAYLOAD_TOO_LARGE, "request_too_large")
    } else {
        (StatusCode::BAD_REQUEST, "invalid_request")
    };
    (
        status,
        Json(rest_contract::OpenAiErrorResponse::invalid_request(
            message,
            None,
            Some(error_code),
        )),
    )
        .into_response()
}

/// Deserializes a JSON request body or rejects with HTTP 400 `invalid_json`.
#[allow(clippy::result_large_err)]
pub(crate) fn parse_json_request_or_reject<Request: DeserializeOwned>(
    request_body_bytes: &[u8],
) -> Result<Request, Response> {
    serde_json::from_slice::<Request>(request_body_bytes).map_err(|json_error| {
        invalid_request_response(
            format!("request body is not valid JSON: {json_error}"),
            None,
            "invalid_json",
        )
    })
}

/// Allocates the next local request identifier or returns HTTP 503 `request_id_exhausted`.
#[allow(clippy::result_large_err)]
pub(crate) fn allocate_request_identifier_or_reject(
    application_state: &ApplicationState,
) -> Result<u64, Response> {
    allocate_chat_request_id(&application_state.next_chat_request_id)
        .ok_or_else(request_identifier_exhausted_response)
}

/// Returns the current worker health snapshot when ready, or HTTP 503 otherwise.
#[allow(clippy::result_large_err)]
pub(crate) fn require_ready_worker_health_snapshot(
    application_state: &ApplicationState,
) -> Result<crate::WorkerHealthSnapshot, Response> {
    let worker_health_snapshot = application_state
        .generation_executor
        .worker_health_snapshot();
    if !worker_health_snapshot.status.is_ready() {
        return Err(worker_unavailable_response());
    }
    Ok(worker_health_snapshot)
}

/// Verifies the worker is ready and resolves `requested_model` against the
/// discovered model catalog, returning HTTP 503 when the worker is unavailable
/// or HTTP 400 `model_not_found` when no discovered model matches.
#[allow(clippy::result_large_err)]
pub(crate) fn resolve_discovered_model_when_worker_ready(
    application_state: &ApplicationState,
    requested_model: &str,
) -> Result<config::DiscoveredModel, Response> {
    let _worker_health_snapshot = require_ready_worker_health_snapshot(application_state)?;
    let discovered_models = application_state.discovered_models_snapshot();
    let known_model_ids = discovered_models
        .iter()
        .map(|discovered_model| discovered_model.model_id.as_str())
        .collect::<Vec<_>>();
    let resolved_model_id = config::resolve_model_id(requested_model, &known_model_ids);
    discovered_models
        .into_iter()
        .find(|discovered_model| discovered_model.model_id == resolved_model_id)
        .ok_or_else(|| {
            invalid_request_response(
                "model is not available to the local worker",
                Some("model"),
                "model_not_found",
            )
        })
}

pub(crate) fn worker_unavailable_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(rest_contract::OpenAiErrorResponse::service_unavailable(
            "the local worker is unavailable",
            Some("worker_unavailable"),
        )),
    )
        .into_response()
}

pub(crate) fn request_identifier_exhausted_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(rest_contract::OpenAiErrorResponse::service_unavailable(
            "the local request identifier space is exhausted",
            Some("request_id_exhausted"),
        )),
    )
        .into_response()
}

pub(crate) fn generation_start_error_response(start_error: GenerationStartError) -> Response {
    generation_start_error_response_with_transport_limit(start_error, |_, _| {
        request_too_large_response("the request exceeded the local IPC transport limit")
    })
}

pub(crate) fn generation_start_error_response_with_transport_limit(
    start_error: GenerationStartError,
    on_request_too_large: impl FnOnce(usize, usize) -> Response,
) -> Response {
    match start_error {
        GenerationStartError::CapacityUnavailable => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(rest_contract::OpenAiErrorResponse::capacity_unavailable(
                "the generation queue is full",
            )),
        )
            .into_response(),
        GenerationStartError::ModelLoadFailed {
            model_load_failure_reason,
        } => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(model_load_failed_body(model_load_failure_reason)),
        )
            .into_response(),
        GenerationStartError::RequestTooLarge {
            actual_ipc_message_bytes,
            maximum_ipc_message_bytes,
        } => on_request_too_large(actual_ipc_message_bytes, maximum_ipc_message_bytes),
        GenerationStartError::WorkerUnavailable => worker_unavailable_response(),
    }
}

pub(crate) fn request_too_large_response(message: impl Into<String>) -> Response {
    (
        StatusCode::PAYLOAD_TOO_LARGE,
        Json(rest_contract::OpenAiErrorResponse::invalid_request(
            message,
            None,
            Some("request_too_large"),
        )),
    )
        .into_response()
}

/// The error body for a model that would not load, carrying the sentence and
/// next step a person should see for this kind of failure (a damaged file
/// needs a fresh download, not a smaller model).
pub(crate) fn model_load_failed_body(
    model_load_failure_reason: String,
) -> rest_contract::OpenAiErrorResponse {
    let failure_identity = ipc_protocol::identify_model_load_failure(&model_load_failure_reason);
    rest_contract::OpenAiErrorResponse::model_load_failed(
        model_load_failure_reason,
        failure_identity.plain_sentence,
        failure_identity.next_step,
    )
}

#[cfg(test)]
#[path = "request_rejections_tests.rs"]
mod request_rejections_tests;
