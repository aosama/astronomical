use crate::rest::worker_replacement_wait::lock_configuration_transition_for_generation;
use std::collections::VecDeque;

use axum::{
    Json,
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response, sse::Event, sse::Sse},
};
use futures_util::stream;
use ipc_protocol::RequestId;
use rest_contract::{
    OpenAiErrorResponse, OpenAiResponseRequestConfiguration, OpenAiResponseStreamEvent,
    OpenAiResponsesRequest, OpenAiResponsesRequestParts, OpenAiResponsesValidationError,
};

use crate::application::ApplicationState;
use crate::rest::openai::chat_generation_admission::{
    allocate_chat_request_identifier, apply_configured_generation_settings,
    generation_start_rejection_response, generation_timestamp,
    request_generation_settings_presence, resolve_chat_target_model,
    start_chat_generation_after_admission, worker_unavailable_response,
};
use crate::{ChatGenerationStreamEvent, OpenAiResponsesCollector, OpenAiResponsesStreamEncoder};

pub(crate) async fn create_response(
    State(application_state): State<ApplicationState>,
    request_body_bytes: Bytes,
) -> Response {
    let responses_request = match parse_responses_request(request_body_bytes.as_ref()) {
        Ok(responses_request) => responses_request,
        Err(rejection_response) => return rejection_response,
    };
    let request_parts = match responses_request.into_parts() {
        Ok(request_parts) => request_parts,
        Err(validation_error) => {
            return responses_validation_rejection_response(validation_error);
        }
    };
    // Policy resolution and queue admission must observe one side of a worker
    // replacement, so a request that arrives during one waits for it to end.
    let configuration_transition_guard =
        lock_configuration_transition_for_generation(&application_state).await;
    let resolved_model_id =
        match resolve_chat_target_model(&application_state, &request_parts.model, "Responses") {
            Ok(resolved_model_id) => resolved_model_id,
            Err(rejection_response) => return rejection_response,
        };
    let prepared_generation = match prepare_responses_generation(
        &application_state,
        request_parts,
        resolved_model_id,
        request_body_bytes.len(),
    ) {
        Ok(prepared_generation) => prepared_generation,
        Err(rejection_response) => return rejection_response,
    };
    start_responses_generation_and_respond(
        &application_state,
        prepared_generation,
        configuration_transition_guard,
    )
    .await
}

/// Admits the prepared generation to the worker queue and answers with its
/// response, or with the rejection that stopped it.
async fn start_responses_generation_and_respond(
    application_state: &ApplicationState,
    prepared_generation: PreparedResponsesGeneration,
    configuration_transition_guard: tokio::sync::MutexGuard<'_, ()>,
) -> Response {
    let PreparedResponsesGeneration {
        chat_generation_command,
        request_id,
        reply_plan,
    } = prepared_generation;
    let model_id = chat_generation_command.model.clone();
    let generation_start_result = start_chat_generation_after_admission(
        application_state,
        chat_generation_command,
        configuration_transition_guard,
    )
    .await;
    let stream_event_receiver = match generation_start_result {
        Ok(stream_event_receiver) => stream_event_receiver,
        Err(generation_start_error) => {
            return generation_start_rejection_response(generation_start_error);
        }
    };
    let created_at_unix_seconds = match generation_timestamp(
        "the local server could not timestamp the response",
        "response_timestamp_failed",
    ) {
        Ok(created_at_unix_seconds) => created_at_unix_seconds,
        Err(rejection_response) => return rejection_response,
    };
    let response_presentation = OpenAiResponsePresentation {
        response_id: format!(
            "resp_{}-{request_id}",
            application_state.completion_id_namespace
        ),
        created_at_unix_seconds,
        model_id,
        instructions: reply_plan.instructions,
        request_configuration: reply_plan.request_configuration,
    };
    respond_with_responses_completion(
        stream_event_receiver,
        response_presentation,
        reply_plan.should_stream_response,
        reply_plan.reasoning_excluded,
        &reply_plan.structured_output,
    )
    .await
}

/// How the answer is delivered and presented once the generation has started.
struct ResponsesReplyPlan {
    should_stream_response: bool,
    reasoning_excluded: bool,
    structured_output: Option<rest_contract::OpenAiStructuredOutput>,
    instructions: Option<String>,
    request_configuration: OpenAiResponseRequestConfiguration,
}

/// A Responses request that has been translated and given its request
/// identifier, ready for queue admission.
struct PreparedResponsesGeneration {
    chat_generation_command: ipc_protocol::ChatGenerationCommand,
    request_id: u64,
    reply_plan: ResponsesReplyPlan,
}

/// Reads what the reply needs from the request parts before translation
/// consumes them.
fn responses_reply_plan(request_parts: &OpenAiResponsesRequestParts) -> ResponsesReplyPlan {
    ResponsesReplyPlan {
        should_stream_response: request_parts.stream,
        reasoning_excluded: request_parts.reasoning_excluded,
        structured_output: request_parts.structured_output.clone(),
        instructions: request_parts.instructions.clone(),
        request_configuration: request_parts.response_configuration(),
    }
}

/// Turns the validated request parts into the IPC generation command,
/// allocating the request identifier after the reply plan is read.
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
fn prepare_responses_generation(
    application_state: &ApplicationState,
    request_parts: OpenAiResponsesRequestParts,
    resolved_model_id: String,
    request_body_byte_count: usize,
) -> Result<PreparedResponsesGeneration, Response> {
    let reply_plan = responses_reply_plan(&request_parts);
    let settings_presence = request_generation_settings_presence(
        request_parts.requested_maximum_output_tokens,
        request_parts.temperature,
        request_parts.top_p,
    );
    let request_id = allocate_chat_request_identifier(application_state)?;
    let chat_generation_command = translate_responses_request(request_id, request_parts)?;
    let chat_generation_command = finalize_responses_generation_command(
        application_state,
        chat_generation_command,
        resolved_model_id,
        request_id,
        reply_plan.should_stream_response,
        request_body_byte_count,
        settings_presence,
    );
    Ok(PreparedResponsesGeneration {
        chat_generation_command,
        request_id,
        reply_plan,
    })
}

/// Parses the request body, rejecting malformed JSON before any state is
/// touched.
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
fn parse_responses_request(request_body_bytes: &[u8]) -> Result<OpenAiResponsesRequest, Response> {
    serde_json::from_slice::<OpenAiResponsesRequest>(request_body_bytes).map_err(|json_error| {
        invalid_request_response(
            format!("request body is not valid JSON: {json_error}"),
            None,
            "invalid_json",
        )
    })
}

/// Translates the validated request parts into the IPC generation command.
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
fn translate_responses_request(
    request_id: u64,
    request_parts: OpenAiResponsesRequestParts,
) -> Result<ipc_protocol::ChatGenerationCommand, Response> {
    super::responses_translation::translate_openai_responses_request_parts(
        RequestId::new(request_id),
        request_parts,
    )
    .map_err(|translation_error| {
        invalid_request_response(translation_error.to_string(), None, "invalid_request")
    })
}

/// Pins the resolved model onto the command and applies the reloadable
/// generation defaults for every setting the request did not supply, then
/// logs the acceptance.
#[allow(clippy::too_many_arguments)]
fn finalize_responses_generation_command(
    application_state: &ApplicationState,
    mut chat_generation_command: ipc_protocol::ChatGenerationCommand,
    resolved_model_id: String,
    request_id: u64,
    should_stream_response: bool,
    request_body_bytes: usize,
    settings_presence: crate::config::request_generation_defaults::RequestGenerationSettingsPresence,
) -> ipc_protocol::ChatGenerationCommand {
    apply_configured_generation_settings(
        application_state,
        &mut chat_generation_command,
        resolved_model_id,
        settings_presence,
        // The chat window does not use this endpoint; its clients are agents.
        crate::serving::skill_declaration::SkillNoteReader::Agent,
    );
    tracing::info!(
        request_id,
        model = %chat_generation_command.model,
        message_count = chat_generation_command.messages.len(),
        tool_count = chat_generation_command.tools.len(),
        stream = should_stream_response,
        request_body_bytes,
        request_supplied_temperature = settings_presence.temperature,
        temperature_thousandths =
            chat_generation_command.settings.temperature_thousandths,
        "accepted REST Responses request"
    );
    chat_generation_command
}

/// Dispatches to the non-streaming collector or the server-sent-events
/// encoder, attaching the unenforced structured output warning either way.
async fn respond_with_responses_completion(
    stream_event_receiver: tokio::sync::mpsc::Receiver<ChatGenerationStreamEvent>,
    response_presentation: OpenAiResponsePresentation,
    should_stream_response: bool,
    reasoning_excluded: bool,
    structured_output: &Option<rest_contract::OpenAiStructuredOutput>,
) -> Response {
    if !should_stream_response {
        return crate::serving::structured_output::attach_unenforced_structured_output_warning(
            create_non_streaming_response(
                stream_event_receiver,
                response_presentation,
                reasoning_excluded,
                structured_output.as_ref(),
            )
            .await,
            structured_output.as_ref(),
        );
    }
    let OpenAiResponsePresentation {
        response_id,
        created_at_unix_seconds,
        model_id,
        instructions,
        request_configuration,
    } = response_presentation;
    crate::serving::structured_output::attach_unenforced_structured_output_warning(
        create_streaming_response(
            stream_event_receiver,
            OpenAiResponsesStreamEncoder::new(
                response_id,
                created_at_unix_seconds,
                model_id,
                instructions,
                request_configuration,
                reasoning_excluded,
            ),
        ),
        structured_output.as_ref(),
    )
}
/// The response identity every `/v1/responses` answer is stamped with: the
/// non-streaming collector and the SSE encoder share these five fields.
struct OpenAiResponsePresentation {
    response_id: String,
    created_at_unix_seconds: u64,
    model_id: String,
    instructions: Option<String>,
    request_configuration: OpenAiResponseRequestConfiguration,
}

async fn create_non_streaming_response(
    mut stream_event_receiver: tokio::sync::mpsc::Receiver<ChatGenerationStreamEvent>,
    response_presentation: OpenAiResponsePresentation,
    reasoning_excluded: bool,
    structured_output: Option<&rest_contract::OpenAiStructuredOutput>,
) -> Response {
    let OpenAiResponsePresentation {
        response_id,
        created_at_unix_seconds,
        model_id,
        instructions,
        request_configuration,
    } = response_presentation;
    let mut response_collector = OpenAiResponsesCollector::new(
        response_id,
        created_at_unix_seconds,
        model_id,
        instructions,
        request_configuration,
    );
    while let Some(stream_event) = stream_event_receiver.recv().await {
        if let Some(rejection_response) = failed_responses_error_response(&stream_event) {
            return rejection_response;
        }
        if let ChatGenerationStreamEvent::Completed {
            prompt_token_count,
            generated_token_count,
            reasoning_token_count,
            astro_ssd_prompt_cache_restored_token_count,
            reason,
        } = stream_event
        {
            if structured_output.is_some() {
                response_collector.replace_output_text_with_extracted_json();
            }
            return match response_collector.into_response(
                prompt_token_count,
                generated_token_count,
                astro_ssd_prompt_cache_restored_token_count,
                reasoning_token_count,
                reason,
            ) {
                Ok(response) => Json(response).into_response(),
                Err(assembly_error) => assembly_failure_response(assembly_error.to_string()),
            };
        }
        if let ChatGenerationStreamEvent::ReasoningFragment(_) = &stream_event
            && reasoning_excluded
        {
            // The model still thought; the token count still lands in usage via
            // the Completed event. Withhold only the client-visible reasoning item.
            continue;
        }
        if let Err(assembly_error) = response_collector.ingest_event(stream_event) {
            return assembly_failure_response(assembly_error.to_string());
        }
    }
    worker_unavailable_response()
}

fn create_streaming_response(
    stream_event_receiver: tokio::sync::mpsc::Receiver<ChatGenerationStreamEvent>,
    mut stream_encoder: OpenAiResponsesStreamEncoder,
) -> Response {
    let initial_events = stream_encoder.initial_events();
    let response_event_stream = stream::unfold(
        (stream_event_receiver, stream_encoder, initial_events),
        |(mut stream_event_receiver, mut stream_encoder, mut pending_events)| async move {
            loop {
                if let Some(response_stream_event) = pending_events.pop_front() {
                    let serialized_event = serialize_stream_event(response_stream_event);
                    return Some((
                        serialized_event,
                        (stream_event_receiver, stream_encoder, pending_events),
                    ));
                }
                if stream_encoder.is_terminal() {
                    return None;
                }
                let stream_event = match stream_event_receiver.recv().await {
                    Some(stream_event) => stream_event,
                    None => ChatGenerationStreamEvent::Error(
                        crate::ChatGenerationStreamErrorCode::WorkerUnavailable,
                    ),
                };
                match stream_encoder.encode(stream_event) {
                    Ok(encoded_events) => pending_events.extend(encoded_events),
                    Err(encoding_error) => {
                        return Some((
                            Err(axum::Error::new(encoding_error)),
                            (stream_event_receiver, stream_encoder, VecDeque::new()),
                        ));
                    }
                }
            }
        },
    );
    Sse::new(response_event_stream)
        .keep_alive(crate::rest::sse_keep_alive::chat_stream_keep_alive())
        .into_response()
}

fn serialize_stream_event(
    response_stream_event: OpenAiResponseStreamEvent,
) -> Result<Event, axum::Error> {
    let event_type = response_stream_event.event_type();
    let serialized_payload =
        serde_json::to_string(&response_stream_event).map_err(axum::Error::new)?;
    Ok(Event::default().event(event_type).data(serialized_payload))
}

/// Maps client-caused worker chat failures to HTTP 400 Responses errors;
/// engine and runtime failures return `None` so the collector surfaces them as
/// service-unavailable failures.
fn failed_responses_error_response(stream_event: &ChatGenerationStreamEvent) -> Option<Response> {
    let ChatGenerationStreamEvent::Failed { reason } = stream_event else {
        return None;
    };
    match reason {
        ipc_protocol::ChatGenerationFailureReason::ContextLengthExceeded {
            actual_total_context_tokens,
            maximum_context_tokens,
        } => Some(invalid_request_response(
            format!(
                "requested context uses {actual_total_context_tokens} tokens, exceeding the {maximum_context_tokens}-token model context window"
            ),
            Some("input"),
            "context_length_exceeded",
        )),
        ipc_protocol::ChatGenerationFailureReason::InvalidRequest { .. } => {
            let wording = super::chat_failure_wording::chat_failure_wording(reason);
            Some(invalid_request_response(
                wording.message,
                None,
                wording.code,
            ))
        }
        _ => None,
    }
}

fn invalid_request_response(
    message: impl Into<String>,
    parameter: Option<&str>,
    code: &'static str,
) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(OpenAiErrorResponse::invalid_request(
            message,
            parameter,
            Some(code),
        )),
    )
        .into_response()
}

/// Renders a Responses contract rejection as HTTP 413 when it is a
/// portable-budget rejection, keeping the OpenAI-shaped error code on the same
/// `request_too_large` path the IPC frame overflow uses.
fn responses_validation_rejection_response(
    validation_error: OpenAiResponsesValidationError,
) -> Response {
    if validation_error.is_request_too_large() {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(OpenAiErrorResponse::invalid_request(
                validation_error.to_string(),
                None,
                Some("request_too_large"),
            )),
        )
            .into_response();
    }
    invalid_request_response(validation_error.to_string(), None, "invalid_request")
}

fn assembly_failure_response(message: String) -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(OpenAiErrorResponse::service_unavailable(
            message,
            Some("response_generation_failed"),
        )),
    )
        .into_response()
}

#[cfg(test)]
#[path = "responses_endpoint_tests.rs"]
mod responses_endpoint_tests;
