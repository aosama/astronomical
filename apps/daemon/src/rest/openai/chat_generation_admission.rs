//! The steps every request that runs as a chat generation takes at the REST
//! edge, whichever OpenAI surface it arrived on: resolve the loaded chat
//! model, allocate the request identifier, fill the settings the request left
//! out from the configured defaults, start the generation while holding the
//! configuration transition until admission, and timestamp the result, with
//! the OpenAI-shaped rejection for each. Chat Completions and Responses each
//! wrote these steps before; each now keeps only its own parsing, translation,
//! logging and response shape.

use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use config::ModelCapabilities;
use rest_contract::OpenAiErrorResponse;
use tokio::sync::{MutexGuard as AsyncMutexGuard, mpsc};

use crate::application::ApplicationState;
use crate::config::request_generation_defaults::{
    RequestGenerationSettingsPresence, apply_generation_defaults,
};
pub(crate) use crate::rest::request_rejections::{
    allocate_request_identifier_or_reject as allocate_chat_request_identifier,
    worker_unavailable_response,
};
use crate::rest::request_rejections::{
    generation_start_error_response_with_transport_limit, invalid_request_response,
    request_too_large_response,
};
use crate::serving::skill_declaration::{SkillNoteReader, declare_astronomical_skill};
use crate::{ChatGenerationStreamEvent, GenerationStartError};

/// The loaded chat model a request may run on: the worker must be ready, the
/// requested name must resolve to a loaded model, and that model must chat.
/// `surface_name` names the generation in the capability refusal ("chat",
/// "Responses").
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
pub(crate) fn resolve_chat_target_model(
    application_state: &ApplicationState,
    requested_model: &str,
    surface_name: &str,
) -> Result<String, Response> {
    let worker_health_snapshot =
        crate::rest::request_rejections::require_ready_worker_health_snapshot(application_state)?;
    let Some(resolved_model_id) = application_state.resolve_available_generation_model_id(
        requested_model,
        worker_health_snapshot.ready_model_id.as_deref(),
    ) else {
        return Err(invalid_request_response(
            "model is not loaded by the local worker",
            Some("model"),
            "model_not_found",
        ));
    };
    if application_state
        .discovered_models_snapshot()
        .iter()
        .find(|discovered_model| discovered_model.model_id == resolved_model_id)
        .is_some_and(|discovered_model| {
            !matches!(discovered_model.capabilities, ModelCapabilities::Chat(_))
        })
    {
        return Err(invalid_request_response(
            format!("the requested model does not support {surface_name} generation"),
            Some("model"),
            "model_capability_mismatch",
        ));
    }
    Ok(resolved_model_id)
}

/// Which generation settings the request supplied, so the configured
/// defaults fill only the gaps. Repetition penalty is never request-supplied
/// on the OpenAI surfaces.
pub(crate) fn request_generation_settings_presence(
    requested_maximum_output_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
) -> RequestGenerationSettingsPresence {
    RequestGenerationSettingsPresence {
        maximum_output_tokens: requested_maximum_output_tokens.is_some(),
        temperature: temperature.is_some(),
        top_p: top_p.is_some(),
        repetition_penalty: false,
    }
}

/// Pins the resolved model onto the command, fills every setting the request
/// did not supply from the configured defaults, and declares the
/// Astronomical skill when the configuration asks for it.
pub(crate) fn apply_configured_generation_settings(
    application_state: &ApplicationState,
    chat_generation_command: &mut ipc_protocol::ChatGenerationCommand,
    resolved_model_id: String,
    settings_presence: RequestGenerationSettingsPresence,
    skill_note_reader: SkillNoteReader,
) {
    chat_generation_command.model = resolved_model_id;
    apply_generation_defaults(
        application_state.reloadable_config.as_ref(),
        &chat_generation_command.model,
        settings_presence,
        &mut chat_generation_command.settings,
    );
    declare_astronomical_skill(
        application_state.reloadable_config.as_ref(),
        &mut chat_generation_command.messages,
        &mut chat_generation_command.settings.pinned_prefix_breakpoints,
        skill_note_reader,
    );
    crate::model_database::apply_attached_knowledge_pack(
        &application_state.knowledge_pack_registry,
        &chat_generation_command.model,
        &mut chat_generation_command.messages,
        &mut chat_generation_command.settings.pinned_prefix_breakpoints,
    );
}

/// Allocates a request identifier, translates the request into a
/// `ChatGenerationCommand`, pins the resolved model, and applies configured
/// generation defaults for every setting the caller omitted.
#[allow(clippy::result_large_err)]
pub(crate) fn allocate_and_prepare_chat_generation_command(
    application_state: &ApplicationState,
    resolved_model_id: String,
    settings_presence: RequestGenerationSettingsPresence,
    skill_note_reader: SkillNoteReader,
    translate_request: impl FnOnce(u64) -> Result<ipc_protocol::ChatGenerationCommand, Response>,
) -> Result<(u64, ipc_protocol::ChatGenerationCommand), Response> {
    let request_id = allocate_chat_request_identifier(application_state)?;
    let mut chat_generation_command = translate_request(request_id)?;
    apply_configured_generation_settings(
        application_state,
        &mut chat_generation_command,
        resolved_model_id,
        settings_presence,
        skill_note_reader,
    );
    Ok((request_id, chat_generation_command))
}

/// Starts the generation and releases the configuration transition as soon
/// as the request is admitted to the queue, or as soon as its start fails, so
/// a worker replacement waits only for admission, never for the reply.
pub(crate) async fn start_chat_generation_after_admission(
    application_state: &ApplicationState,
    chat_generation_command: ipc_protocol::ChatGenerationCommand,
    configuration_transition_guard: AsyncMutexGuard<'_, ()>,
) -> Result<mpsc::Receiver<ChatGenerationStreamEvent>, GenerationStartError> {
    let (admission_sender, admission_receiver) = tokio::sync::oneshot::channel();
    let generation_start_future = application_state
        .generation_executor
        .start_chat_generation_with_admission_signal(chat_generation_command, admission_sender);
    crate::rest::worker_replacement_wait::await_admitted_start(
        configuration_transition_guard,
        admission_receiver,
        generation_start_future,
    )
    .await
}

pub(crate) enum AdmittedChatGeneration {
    Started {
        stream_event_receiver: mpsc::Receiver<ChatGenerationStreamEvent>,
        created_at_unix_seconds: u64,
    },
    Rejected(Response),
}

/// Admits a chat generation command to the worker queue and stamps its
/// creation Unix timestamp, mapping any start or clock error to an HTTP response.
pub(crate) async fn admit_and_timestamp_chat_generation(
    application_state: &ApplicationState,
    chat_generation_command: ipc_protocol::ChatGenerationCommand,
    configuration_transition_guard: AsyncMutexGuard<'_, ()>,
    timestamp_failure_message: &'static str,
    timestamp_failure_code: &'static str,
) -> AdmittedChatGeneration {
    let stream_event_receiver = match start_chat_generation_after_admission(
        application_state,
        chat_generation_command,
        configuration_transition_guard,
    )
    .await
    {
        Ok(stream_event_receiver) => stream_event_receiver,
        Err(start_error) => {
            return AdmittedChatGeneration::Rejected(generation_start_rejection_response(
                start_error,
            ));
        }
    };
    match generation_timestamp(timestamp_failure_message, timestamp_failure_code) {
        Ok(created_at_unix_seconds) => AdmittedChatGeneration::Started {
            stream_event_receiver,
            created_at_unix_seconds,
        },
        Err(rejection_response) => AdmittedChatGeneration::Rejected(rejection_response),
    }
}

/// Reads the wall clock for the reply's timestamp, rejecting with
/// `failure_message` and `failure_code` when the local clock predates the
/// Unix epoch.
// The Err variant carries the fully built axum response; it is large but
// constructed once and moved once, so boxing it would only add indirection.
#[allow(clippy::result_large_err)]
pub(crate) fn generation_timestamp(
    failure_message: &'static str,
    failure_code: &'static str,
) -> Result<u64, Response> {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration_since_epoch) => Ok(duration_since_epoch.as_secs()),
        Err(system_time_error) => {
            tracing::error!(error = %system_time_error, "system clock predates the Unix epoch");
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(OpenAiErrorResponse::service_unavailable(
                    failure_message,
                    Some(failure_code),
                )),
            )
                .into_response())
        }
    }
}

/// Maps a failed generation start to its OpenAI-shaped HTTP rejection.
pub(crate) fn generation_start_rejection_response(
    generation_start_error: GenerationStartError,
) -> Response {
    generation_start_error_response_with_transport_limit(
        generation_start_error,
        |actual_ipc_message_bytes, maximum_ipc_message_bytes| {
            request_too_large_response(format!(
                "the request expands to {actual_ipc_message_bytes} bytes for local processing, exceeding the {maximum_ipc_message_bytes}-byte limit; reduce image sizes or conversation history"
            ))
        },
    )
}

#[cfg(test)]
#[path = "chat_generation_admission_tests.rs"]
mod chat_generation_admission_tests;
