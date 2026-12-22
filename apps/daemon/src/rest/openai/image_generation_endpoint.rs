//! OpenAI-compatible image generation with complete validation before shared queue admission.

use crate::rest::worker_replacement_wait::{
    await_admitted_start, lock_configuration_transition_for_generation,
};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Json,
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use config::ModelCapabilities;
use ipc_protocol::{
    ImageGenerationCommand, ImageGenerationFailureReason, ImageGenerationSettings, ProtocolError,
    RequestId, WorkerCommand, encode_command,
};
use rest_contract::{
    OpenAiErrorResponse, OpenAiGeneratedImageParts, OpenAiImageGenerationRequest,
    OpenAiImageGenerationRequestParts, OpenAiImageGenerationResponse,
    OpenAiImageGenerationValidationError,
};

use crate::rest::request_rejections::{
    allocate_request_identifier_or_reject, generation_start_error_response_with_transport_limit,
    invalid_request_response, parse_json_request_or_reject, request_too_large_response,
    resolve_discovered_model_when_worker_ready, worker_unavailable_response,
};
use crate::serving::request_seed::generated_seed;
use crate::{
    GenerationStartError, ImageGenerationExecutionError, ImageGenerationOutput,
    application::ApplicationState,
};

pub(crate) async fn create_image_generation(
    State(application_state): State<ApplicationState>,
    request_body_bytes: Bytes,
) -> Response {
    let image_request = match parse_image_generation_request(request_body_bytes.as_ref()) {
        Ok(image_request) => image_request,
        Err(rejection_response) => return rejection_response,
    };
    let request_parts = match image_request.into_parts() {
        Ok(request_parts) => request_parts,
        Err(validation_error) => return image_validation_rejection_response(validation_error),
    };

    // This lock keeps validation, immutable queue admission, and configuration replacement on one
    // side of the same generation, while releasing before a queued request waits for execution.
    let configuration_transition_guard =
        lock_configuration_transition_for_generation(&application_state).await;
    let target_model = match resolve_image_target_model(&application_state, &request_parts) {
        Ok(target_model) => target_model,
        Err(rejection_response) => return rejection_response,
    };
    let request_id = match allocate_request_identifier_or_reject(&application_state) {
        Ok(request_id) => request_id,
        Err(rejection_response) => return rejection_response,
    };
    let image_generation_command = build_image_generation_command(
        request_id,
        &target_model.resolved_model_id,
        request_parts,
        target_model.image_capabilities,
    );
    if let Err(transport_error) = encode_command(&WorkerCommand::GenerateImage(
        image_generation_command.clone(),
    )) {
        return transport_validation_error_response(transport_error);
    }

    let (admission_sender, admission_receiver) = tokio::sync::oneshot::channel();
    let generation_start_future = application_state
        .generation_executor
        .start_image_generation_with_admission_signal(image_generation_command, admission_sender);
    let generation_start_result = await_admitted_start(
        configuration_transition_guard,
        admission_receiver,
        generation_start_future,
    )
    .await;
    let image_result_receiver = match generation_start_result {
        Ok(image_result_receiver) => image_result_receiver,
        Err(start_error) => return generation_start_error_response(start_error),
    };
    respond_with_image_completion(
        request_id,
        image_result_receiver,
        target_model.model_revision,
    )
    .await
}

/// Parses the request body, rejecting malformed JSON before any state is
/// touched.
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
fn parse_image_generation_request(
    request_body_bytes: &[u8],
) -> Result<OpenAiImageGenerationRequest, Response> {
    parse_json_request_or_reject(request_body_bytes)
}

/// One discovered image model a request resolved to, carrying the resolved
/// serving identifier, the text-to-image capability envelope, and the model
/// revision stamped into successful responses.
struct ImageGenerationTargetModel {
    resolved_model_id: String,
    image_capabilities: config::ImageGenerationCapabilities,
    model_revision: String,
}

/// Resolves the image target model against worker readiness, the available
/// model alias table, and the model's text-to-image capability envelope.
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
fn resolve_image_target_model(
    application_state: &ApplicationState,
    request_parts: &OpenAiImageGenerationRequestParts,
) -> Result<ImageGenerationTargetModel, Response> {
    let discovered_model =
        resolve_discovered_model_when_worker_ready(application_state, &request_parts.model)?;
    let ModelCapabilities::ImageGeneration(image_capabilities) = &discovered_model.capabilities
    else {
        return Err(invalid_request_response(
            "the requested model does not support text-to-image generation",
            Some("model"),
            "model_capability_mismatch",
        ));
    };
    if !image_capabilities.supports_text_to_image {
        return Err(invalid_request_response(
            "the requested model does not support text-to-image generation",
            Some("model"),
            "model_capability_mismatch",
        ));
    }
    // Out-of-envelope dimensions are rejected before request-id allocation and queue
    // admission so a doomed request never wins the active-generation permit or triggers a
    // model swap that the post-swap capability check would immediately undo.
    if let Some((parameter_name, violation_message)) = image_capabilities.image_dimension_violation(
        &discovered_model.model_id,
        request_parts.width,
        request_parts.height,
    ) {
        tracing::debug!(
            model = %discovered_model.model_id,
            parameter = parameter_name,
            reason = %violation_message,
            "rejected an image request outside the model capability envelope"
        );
        return Err(invalid_request_response(
            violation_message,
            Some(parameter_name),
            "invalid_request",
        ));
    }
    let image_capabilities = *image_capabilities;
    Ok(ImageGenerationTargetModel {
        resolved_model_id: discovered_model.model_id,
        image_capabilities,
        model_revision: discovered_model.revision,
    })
}

/// Translates the validated request parts into the IPC image generation
/// command, pinning the resolved model and the request identifier.
fn build_image_generation_command(
    request_id: u64,
    resolved_model_id: &str,
    request_parts: OpenAiImageGenerationRequestParts,
    image_capabilities: config::ImageGenerationCapabilities,
) -> ImageGenerationCommand {
    // The diffusion schedule is a discovery fact of the model family: image workers start idle
    // and only publish their capabilities after the request-triggered model swap, so the
    // family's canonical step count is read from discovery rather than from worker state.
    let effective_seed = request_parts
        .seed
        .unwrap_or_else(|| generated_seed(request_id));
    ImageGenerationCommand {
        request_id: RequestId::new(request_id),
        model: resolved_model_id.to_owned(),
        prompt: request_parts.prompt,
        settings: ImageGenerationSettings {
            width_pixels: request_parts.width,
            height_pixels: request_parts.height,
            steps: image_capabilities.default_steps,
            guidance_thousandths: 1_000,
            seed: effective_seed,
        },
    }
}

/// Receives the worker's image output, maps execution failures to their
/// OpenAI-shaped rejections, and stamps the completion with the wall clock.
async fn respond_with_image_completion(
    request_id: u64,
    mut image_result_receiver: tokio::sync::mpsc::Receiver<
        Result<ImageGenerationOutput, ImageGenerationExecutionError>,
    >,
    model_revision: String,
) -> Response {
    let image_output = match image_result_receiver.recv().await {
        Some(Ok(image_output)) => image_output,
        Some(Err(image_error)) => return image_execution_error_response(request_id, image_error),
        None => return worker_unavailable_response(),
    };
    let created_at_unix_seconds = match image_response_timestamp() {
        Ok(created_at_unix_seconds) => created_at_unix_seconds,
        Err(rejection_response) => return rejection_response,
    };
    Json(OpenAiImageGenerationResponse::new(
        created_at_unix_seconds,
        OpenAiGeneratedImageParts {
            b64_json: STANDARD.encode(image_output.generated_image.encoded_bytes),
            mime_type: image_output.generated_image.mime_type,
            model_revision,
            effective_seed: image_output.result_metadata.seed,
            width: image_output.result_metadata.width_pixels,
            height: image_output.result_metadata.height_pixels,
        },
    ))
    .into_response()
}

/// Reads the wall clock for the response timestamp, rejecting with the worker
/// unavailability shape when the local clock predates the Unix epoch.
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
fn image_response_timestamp() -> Result<u64, Response> {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration_since_epoch) => Ok(duration_since_epoch.as_secs()),
        Err(system_time_error) => {
            tracing::error!(error = %system_time_error, "system clock predates the Unix epoch");
            Err(worker_unavailable_response())
        }
    }
}

/// Maps an image contract rejection to its OpenAI-shaped HTTP 400 response,
/// naming the offending request parameter.
fn image_validation_rejection_response(
    validation_error: OpenAiImageGenerationValidationError,
) -> Response {
    invalid_request_response(
        validation_error.to_string(),
        Some(image_validation_parameter(&validation_error)),
        "invalid_request",
    )
}

fn image_validation_parameter(error: &OpenAiImageGenerationValidationError) -> &'static str {
    match error {
        OpenAiImageGenerationValidationError::UnknownField { .. } => "request",
        OpenAiImageGenerationValidationError::BlankModel => "model",
        OpenAiImageGenerationValidationError::BlankPrompt => "prompt",
        OpenAiImageGenerationValidationError::UnsupportedDimension { parameter_name, .. } => {
            parameter_name
        }
        OpenAiImageGenerationValidationError::UnsupportedResponseFormat { .. } => "response_format",
        OpenAiImageGenerationValidationError::UnsupportedImageCount { .. } => "n",
    }
}

const IMAGE_TRANSPORT_LIMIT_MESSAGE: &str =
    "the image request exceeds the local worker transport limit";

fn generation_start_error_response(start_error: GenerationStartError) -> Response {
    generation_start_error_response_with_transport_limit(start_error, |_, _| {
        request_too_large_response(IMAGE_TRANSPORT_LIMIT_MESSAGE)
    })
}

fn image_execution_error_response(
    request_id: u64,
    image_error: ImageGenerationExecutionError,
) -> Response {
    match image_error {
        ImageGenerationExecutionError::WorkerFailure(
            ImageGenerationFailureReason::InvalidRequest { reason },
        ) => {
            tracing::warn!(request_id, reason = %reason, "image worker rejected a validated request");
            invalid_request_response(
                "the image request was rejected by the local worker",
                None,
                "invalid_request",
            )
        }
        ImageGenerationExecutionError::WorkerFailure(
            ImageGenerationFailureReason::ModelDoesNotSupportImageGeneration,
        ) => invalid_request_response(
            "the requested model does not support image generation",
            Some("model"),
            "model_capability_mismatch",
        ),
        ImageGenerationExecutionError::WorkerFailure(ImageGenerationFailureReason::EngineBusy) => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(OpenAiErrorResponse::capacity_unavailable(
                "the image engine is busy",
            )),
        )
            .into_response(),
        ImageGenerationExecutionError::WorkerFailure(
            ImageGenerationFailureReason::EncodingFailed { reason },
        ) => {
            tracing::error!(request_id, reason = %reason, "image worker could not encode its output");
            image_worker_failure_response()
        }
        ImageGenerationExecutionError::WorkerFailure(
            ImageGenerationFailureReason::FatalExecution { reason },
        ) => {
            tracing::error!(request_id, reason = %reason, "image worker execution failed");
            image_worker_failure_response()
        }
        ImageGenerationExecutionError::WorkerFailure(ImageGenerationFailureReason::Cancelled)
        | ImageGenerationExecutionError::WorkerUnavailable => worker_unavailable_response(),
        ImageGenerationExecutionError::DeadlineExceeded => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(OpenAiErrorResponse::service_unavailable(
                "image generation exceeded its bounded execution deadline",
                Some("image_generation_timeout"),
            )),
        )
            .into_response(),
    }
}

fn image_worker_failure_response() -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(OpenAiErrorResponse::service_unavailable(
            "image generation failed in the local worker",
            Some("image_generation_failed"),
        )),
    )
        .into_response()
}

fn transport_validation_error_response(transport_error: ProtocolError) -> Response {
    match transport_error {
        ProtocolError::OutgoingMessageTooLarge { .. } => {
            request_too_large_response(IMAGE_TRANSPORT_LIMIT_MESSAGE)
        }
        serialization_error => {
            tracing::error!(error = %serialization_error, "could not validate image IPC transport");
            worker_unavailable_response()
        }
    }
}
#[cfg(test)]
#[path = "image_generation_endpoint_tests.rs"]
mod image_generation_endpoint_tests;
