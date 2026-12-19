//! The speech-to-text endpoint, `POST /v1/audio/transcriptions`, in OpenAI's
//! `multipart/form-data` request shape.

use axum::{
    Json,
    extract::State,
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use rest_contract::{
    OpenAiErrorResponse, OpenAiTranscriptionRequestParts, OpenAiTranscriptionResponse,
    parse_openai_transcription_multipart,
};
use transcription_contract::{TranscriptionFailure, TranscriptionResponseFormat};

use crate::application::{ApplicationState, allocate_chat_request_id};
use crate::rest::request_rejections::{
    generation_start_error_response, invalid_request_response,
    request_identifier_exhausted_response, worker_unavailable_response,
};
use crate::rest::worker_replacement_wait::{
    await_admitted_start, lock_configuration_transition_for_generation,
};
use crate::serving::transcription_service::{
    TranscriptionModelResolutionError, build_transcription_command, resolve_transcription_model,
};
use crate::{TranscriptionExecutionError, TranscriptionOutput};

const LANGUAGE_HEADER: &str = "x-astronomical-language";
const DURATION_HEADER: &str = "x-astronomical-duration-seconds";

pub(crate) async fn create_transcription(
    State(application_state): State<ApplicationState>,
    request_headers: HeaderMap,
    request_body_bytes: axum::body::Bytes,
) -> Response {
    let content_type = request_headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let request_parts =
        match parse_openai_transcription_multipart(content_type, &request_body_bytes) {
            Ok(parts) => parts,
            Err(parse_error) => {
                return invalid_request_response(parse_error.to_string(), None, "invalid_request");
            }
        };
    let response_format = request_parts.response_format;
    let configuration_transition_guard =
        lock_configuration_transition_for_generation(&application_state).await;
    let (transcription_command, request_identifier) =
        match prepared_transcription_command(&application_state, request_parts) {
            Ok(prepared) => prepared,
            Err(rejection_response) => return rejection_response,
        };
    let (admission_sender, admission_receiver) = tokio::sync::oneshot::channel();
    let start_future = application_state
        .generation_executor
        .start_transcription_generation_with_admission_signal(
            transcription_command,
            admission_sender,
        );
    let mut result_receiver = match await_admitted_start(
        configuration_transition_guard,
        admission_receiver,
        start_future,
    )
    .await
    {
        Ok(receiver) => receiver,
        Err(start_error) => return generation_start_error_response(start_error),
    };
    match result_receiver.recv().await {
        Some(Ok(transcription_output)) => {
            transcription_response(transcription_output, response_format)
        }
        Some(Err(execution_error)) => {
            transcription_execution_error_response(request_identifier, execution_error)
        }
        None => worker_unavailable_response(),
    }
}

#[allow(clippy::result_large_err)]
fn prepared_transcription_command(
    application_state: &ApplicationState,
    request_parts: OpenAiTranscriptionRequestParts,
) -> Result<(ipc_protocol::TranscriptionCommand, u64), Response> {
    let worker_health_snapshot = application_state
        .generation_executor
        .worker_health_snapshot();
    if !worker_health_snapshot.status.is_ready() {
        return Err(worker_unavailable_response());
    }
    let discovered_models = application_state.discovered_models_snapshot();
    let resolved_model_id = resolve_transcription_model(
        &discovered_models,
        worker_health_snapshot.ready_model_id.as_deref(),
        request_parts.model.as_deref(),
    )
    .map_err(|resolution_error| model_resolution_rejection_response(&resolution_error))?;
    let Some(request_identifier) =
        allocate_chat_request_id(&application_state.next_chat_request_id)
    else {
        return Err(request_identifier_exhausted_response());
    };
    let command = build_transcription_command(
        request_identifier,
        &resolved_model_id,
        request_parts.request,
    );
    Ok((command, request_identifier))
}

fn transcription_response(
    output: TranscriptionOutput,
    response_format: TranscriptionResponseFormat,
) -> Response {
    let mut response = match response_format {
        TranscriptionResponseFormat::Json => (
            StatusCode::OK,
            Json(OpenAiTranscriptionResponse { text: output.text }),
        )
            .into_response(),
        TranscriptionResponseFormat::Text => (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            )],
            output.text,
        )
            .into_response(),
    };
    if let Some(language) = output.detected_language
        && let Ok(header_value) = HeaderValue::from_str(&language)
    {
        response
            .headers_mut()
            .insert(HeaderName::from_static(LANGUAGE_HEADER), header_value);
    }
    if output.duration_seconds.is_finite()
        && let Ok(duration_value) =
            HeaderValue::from_str(&format!("{:.3}", output.duration_seconds))
    {
        response
            .headers_mut()
            .insert(HeaderName::from_static(DURATION_HEADER), duration_value);
    }
    response
}

fn model_resolution_rejection_response(
    resolution_error: &TranscriptionModelResolutionError,
) -> Response {
    match resolution_error {
        TranscriptionModelResolutionError::ModelNotFound { requested_model } => (
            StatusCode::NOT_FOUND,
            Json(OpenAiErrorResponse::invalid_request(
                format!("transcription model `{requested_model}` is not installed"),
                Some("model"),
                Some("model_not_found"),
            )),
        )
            .into_response(),
        TranscriptionModelResolutionError::NotATranscriptionModel { requested_model } => {
            invalid_request_response(
                format!("model `{requested_model}` does not support speech transcription"),
                Some("model"),
                "model_not_transcription_capable",
            )
        }
        TranscriptionModelResolutionError::NoTranscriptionModelInstalled => (
            StatusCode::NOT_FOUND,
            Json(OpenAiErrorResponse::invalid_request(
                "no speech recognition model is installed",
                Some("model"),
                Some("transcription_model_not_installed"),
            )),
        )
            .into_response(),
        TranscriptionModelResolutionError::MultipleTranscriptionModelsInstalled {
            installed_model_ids,
        } => invalid_request_response(
            format!(
                "multiple transcription models are installed ({}); specify `model`",
                installed_model_ids.join(", ")
            ),
            Some("model"),
            "model_required",
        ),
    }
}

fn transcription_execution_error_response(
    request_identifier: u64,
    execution_error: TranscriptionExecutionError,
) -> Response {
    match execution_error {
        TranscriptionExecutionError::WorkerUnavailable => worker_unavailable_response(),
        TranscriptionExecutionError::WorkerFailure(failure) => match failure {
            TranscriptionFailure::InvalidRequest { reason } => {
                invalid_request_response(reason, None, "invalid_request")
            }
            TranscriptionFailure::EngineBusy => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(OpenAiErrorResponse::service_unavailable(
                    "the engine is busy with another request",
                    Some("engine_busy"),
                )),
            )
                .into_response(),
            TranscriptionFailure::Cancelled => (
                StatusCode::REQUEST_TIMEOUT,
                Json(OpenAiErrorResponse::service_unavailable(
                    "the transcription request was cancelled",
                    Some("request_cancelled"),
                )),
            )
                .into_response(),
            TranscriptionFailure::FatalExecution { reason } => {
                tracing::error!(
                    request_id = request_identifier,
                    reason = %reason,
                    "transcription failed in worker"
                );
                // Keep internal worker diagnostics in logs; return a generic safe
                // HTTP 500 body matching the speech endpoint contract.
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(OpenAiErrorResponse::service_unavailable(
                        "the transcription request failed in the local worker",
                        Some("transcription_failed"),
                    )),
                )
                    .into_response()
            }
        },
    }
}
