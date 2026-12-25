//! Chat generation serving over the daemon IPC: schema validation and
//! instruction pairing, worker-health gating, default filling, and stream
//! relaying from the worker executor to the CLI client.

use std::sync::{Arc, RwLock};

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationSettings, ChatMessage,
    ChatToolChoice, DaemonResponse, DaemonTransportError, RequestId, StreamingResponseWriter,
};
use tokio::sync::mpsc;

use super::service::{
    DaemonIpcGenerationContext, generation_start_rejection_reason,
    send_terminal_streaming_response, unknown_model_rejection_reason,
};
use crate::{
    ChatGenerationStreamErrorCode, ChatGenerationStreamEvent,
    application::allocate_chat_request_id,
    config::config_reload::ResolvedRuntimeConfig,
    config::request_generation_defaults::{
        RequestGenerationSettingsPresence, apply_generation_defaults,
    },
    ipc::chat_schema::validated_chat_schema_constraint,
    serving::structured_output::{
        enforced_schema_output_instruction, insert_json_output_instruction,
    },
    worker::health::{WorkerHealthSnapshot, WorkerHealthStatus},
};

/// One IPC chat request payload, grouped so the streaming plumbing takes the
/// request as a unit instead of four loose fields.
pub(super) struct DaemonIpcChatRequest {
    pub(super) model: String,
    pub(super) messages: Vec<ChatMessage>,
    pub(super) settings: ChatGenerationSettings,
    pub(super) schema_json: Option<String>,
}

/// Runs one IPC chat generation: gates on worker readiness, fills defaults,
/// and streams events to the client until a terminal frame.
pub(super) async fn stream_chat_generation(
    generation_context: &DaemonIpcGenerationContext,
    chat_request: DaemonIpcChatRequest,
    streaming_response_writer: StreamingResponseWriter,
) -> Result<(), DaemonTransportError> {
    let DaemonIpcChatRequest {
        model: requested_model_id,
        messages,
        settings,
        schema_json,
    } = chat_request;
    // A malformed schema is a request-shape error, so it rejects before the
    // worker-health gate: the request cannot be served regardless of state.
    let structured_generation_constraint = match schema_json
        .as_deref()
        .map(validated_chat_schema_constraint)
        .transpose()
    {
        Ok(validated_constraint) => validated_constraint,
        Err(schema_rejection_reason) => {
            return reject_generation(streaming_response_writer, schema_rejection_reason).await;
        }
    };
    let messages = prepare_ipc_chat_messages(generation_context, messages, schema_json.as_deref());
    let health_snapshot = generation_context.executor.worker_health_snapshot();
    let dispatched_model_id = match admitted_catalog_model_id(
        &health_snapshot,
        &generation_context.reloadable_config,
        &requested_model_id,
    ) {
        Ok(catalog_model_id) => catalog_model_id,
        Err(rejection_reason) => {
            return reject_generation(streaming_response_writer, rejection_reason).await;
        }
    };
    let Some(request_id_raw) = allocate_chat_request_id(&generation_context.next_chat_request_id)
    else {
        return reject_generation(
            streaming_response_writer,
            "the local request identifier space is exhausted".to_owned(),
        )
        .await;
    };
    let mut messages = messages;
    let mut settings = settings;
    apply_ipc_generation_defaults(
        generation_context,
        &health_snapshot,
        &dispatched_model_id,
        &mut settings,
    );
    let pack_registry = crate::model_database::KnowledgePackRegistry::for_state_directory(
        generation_context.instance_paths.state_directory(),
    );
    crate::model_database::apply_attached_knowledge_pack(
        &pack_registry,
        &dispatched_model_id,
        &mut messages,
        &mut settings.pinned_prefix_breakpoints,
    );
    let generation_command = ChatGenerationCommand {
        request_id: RequestId::new(request_id_raw),
        model: dispatched_model_id,
        messages,
        tools: vec![],
        tool_choice: ChatToolChoice::Auto,
        settings,
        structured_generation: structured_generation_constraint,
    };
    let stream_event_receiver = match generation_context
        .executor
        .start_chat_generation(generation_command)
        .await
    {
        Ok(stream_event_receiver) => stream_event_receiver,
        Err(start_error) => {
            return reject_generation(
                streaming_response_writer,
                generation_start_rejection_reason(start_error),
            )
            .await;
        }
    };
    relay_stream_events(stream_event_receiver, streaming_response_writer).await
}

/// Injects any enforced schema instruction and the configured Astronomical
/// skill declaration into the IPC chat messages before dispatch.
fn prepare_ipc_chat_messages(
    generation_context: &DaemonIpcGenerationContext,
    mut messages: Vec<ipc_protocol::ChatMessage>,
    schema_json: Option<&str>,
) -> Vec<ipc_protocol::ChatMessage> {
    // The token mask clamps the visible channel but never tells the model
    // what shape to plan, so the enforced schema constraint pairs with a
    // system instruction (observed live: masking alone made the model answer
    // `{"error": "Invalid JSON"}` once the brace was forced).
    if let Some(schema_text) = schema_json {
        insert_json_output_instruction(
            &mut messages,
            enforced_schema_output_instruction(schema_text),
        );
    }
    crate::serving::skill_declaration::declare_astronomical_skill(
        generation_context.reloadable_config.as_ref(),
        &mut messages,
        &mut [],
        // The command line's own chat is a terminal client, which an agent
        // drives and which can read the skill.
        crate::serving::skill_declaration::SkillNoteReader::Agent,
    );
    messages
}

/// Answers the client with a terminal rejection frame.
async fn reject_generation(
    streaming_response_writer: StreamingResponseWriter,
    rejection_reason: String,
) -> Result<(), DaemonTransportError> {
    let rejection_response = DaemonResponse::GenerationRejected {
        reason: rejection_reason,
    };
    send_terminal_streaming_response(streaming_response_writer, &rejection_response).await
}

/// The catalog key a request names, for surfaces that do not reject unknown models themselves:
/// a full Hugging Face ID resolves to the installed leaf key, and anything else comes back
/// unchanged. The worker looks models up by the exact catalog key, so every IPC surface must
/// dispatch under it.
pub(super) fn catalog_model_id_or_requested(
    reloadable_config: &Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    requested_model_id: &str,
) -> String {
    let Some(reloadable_config) = reloadable_config else {
        return requested_model_id.to_owned();
    };
    let Ok(live_config) = reloadable_config.read() else {
        return requested_model_id.to_owned();
    };
    let known_model_ids: Vec<&str> = live_config
        .model_policy_catalog
        .keys()
        .map(String::as_str)
        .collect();
    config::resolve_model_id(requested_model_id, &known_model_ids).to_owned()
}

/// Admits a generation the daemon can serve and names the model to dispatch, or returns the
/// reason to reject it: an unavailable worker, or a requested model that is unknown to the live
/// model policy catalog (checked as either a full Hugging Face ID or a leaf alias). The returned
/// ID is the catalog key the request matched, because the worker looks the model up by that exact
/// string: dispatching the full ID the person typed would fail as "the worker is unavailable"
/// with no model loaded (#1898). A known model that is not resident is admitted on purpose: the
/// worker loop swaps or loads it on demand, which is how the CLI auto-loads from a cold daemon.
fn admitted_catalog_model_id(
    health_snapshot: &WorkerHealthSnapshot,
    reloadable_config: &Option<Arc<RwLock<ResolvedRuntimeConfig>>>,
    requested_model_id: &str,
) -> Result<String, String> {
    if health_snapshot.status == WorkerHealthStatus::Unavailable {
        return Err("the daemon worker is not ready to serve chat generation".to_owned());
    }
    let Some(reloadable_config) = reloadable_config else {
        // No policy catalog wired: the worker loop applies its own unknown-model guard.
        return Ok(requested_model_id.to_owned());
    };
    let Ok(live_config) = reloadable_config.read() else {
        return Err("the daemon configuration is temporarily unavailable".to_owned());
    };
    let known_model_ids: Vec<&str> = live_config
        .model_policy_catalog
        .keys()
        .map(String::as_str)
        .collect();
    let catalog_model_id = config::resolve_model_id(requested_model_id, &known_model_ids);
    if known_model_ids.contains(&catalog_model_id) {
        return Ok(catalog_model_id.to_owned());
    }
    let suggested_model_ids = config::near_model_matches(requested_model_id, &known_model_ids);
    Err(unknown_model_rejection_reason(
        requested_model_id,
        &suggested_model_ids,
        "the daemon knows no such model; run `astronomical models list` to see installed models or `astronomical models supported` to see downloadable ones",
    ))
}
fn apply_ipc_generation_defaults(
    generation_context: &DaemonIpcGenerationContext,
    health_snapshot: &WorkerHealthSnapshot,
    model_id: &str,
    generation_settings: &mut ChatGenerationSettings,
) {
    let settings_presence = RequestGenerationSettingsPresence {
        maximum_output_tokens: generation_settings.max_output_tokens != 0,
        temperature: generation_settings.temperature_thousandths.is_some(),
        top_p: generation_settings.top_p_thousandths.is_some(),
        repetition_penalty: generation_settings.repetition_penalty_thousandths.is_some(),
    };
    apply_generation_defaults(
        generation_context.reloadable_config.as_ref(),
        model_id,
        settings_presence,
        generation_settings,
    );
    if generation_settings.max_output_tokens == 0
        && let Some(ready_model_capabilities) = &health_snapshot.ready_model_capabilities
        && let Some(chat_capabilities) = &ready_model_capabilities.chat
    {
        // The worker advertises u32 token counts; the wire settings field is u16.
        generation_settings.max_output_tokens =
            u16::try_from(chat_capabilities.max_output_tokens).unwrap_or(u16::MAX);
    }
}
async fn relay_stream_events(
    mut stream_event_receiver: mpsc::Receiver<ChatGenerationStreamEvent>,
    mut streaming_response_writer: StreamingResponseWriter,
) -> Result<(), DaemonTransportError> {
    while let Some(stream_event) = stream_event_receiver.recv().await {
        let Some(daemon_response) = stream_event_to_daemon_response(stream_event) else {
            // PrefillProgress is worker-internal progress with no CLI presentation.
            continue;
        };
        streaming_response_writer
            .send_response(&daemon_response)
            .await?;
        let is_terminal_frame = matches!(
            daemon_response,
            DaemonResponse::ChatGenerationCompleted { .. }
                | DaemonResponse::ChatGenerationFailed { .. }
                | DaemonResponse::GenerationRejected { .. }
        );
        if is_terminal_frame {
            streaming_response_writer.close().await?;
            return Ok(());
        }
    }
    let eof_failure_response = DaemonResponse::ChatGenerationFailed {
        reason: ChatGenerationFailureReason::FatalExecution {
            reason: "the worker stream ended before completing the generation".to_owned(),
        },
    };
    send_terminal_streaming_response(streaming_response_writer, &eof_failure_response).await
}

fn stream_event_to_daemon_response(
    stream_event: ChatGenerationStreamEvent,
) -> Option<DaemonResponse> {
    match stream_event {
        ChatGenerationStreamEvent::TextFragment(text) => {
            Some(DaemonResponse::ChatGenerationText { text })
        }
        ChatGenerationStreamEvent::ReasoningFragment(text) => {
            Some(DaemonResponse::ChatGenerationReasoning { text })
        }
        ChatGenerationStreamEvent::ToolCall {
            tool_call_index,
            function_name,
            arguments_json,
        } => Some(DaemonResponse::ChatGenerationToolCall {
            tool_call_index,
            function_name,
            arguments_json,
        }),
        ChatGenerationStreamEvent::PrefillProgress { .. }
        | ChatGenerationStreamEvent::DraftingReport(_) => None,
        ChatGenerationStreamEvent::Completed {
            prompt_token_count,
            generated_token_count,
            reasoning_token_count,
            astro_ssd_prompt_cache_restored_token_count,
            reason,
        } => Some(DaemonResponse::ChatGenerationCompleted {
            prompt_token_count,
            generated_token_count,
            reasoning_token_count,
            astro_ssd_prompt_cache_restored_token_count,
            reason,
        }),
        ChatGenerationStreamEvent::Failed { reason } => {
            Some(DaemonResponse::ChatGenerationFailed { reason })
        }
        ChatGenerationStreamEvent::Error(stream_error_code) => {
            Some(DaemonResponse::ChatGenerationFailed {
                reason: ChatGenerationFailureReason::FatalExecution {
                    reason: stream_error_code_to_failure_reason(stream_error_code),
                },
            })
        }
    }
}

fn stream_error_code_to_failure_reason(stream_error_code: ChatGenerationStreamErrorCode) -> String {
    match stream_error_code {
        ChatGenerationStreamErrorCode::WorkerUnavailable => {
            "the worker became unavailable during the generation".to_owned()
        }
    }
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod chat_tests;
