use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationCommand,
    ChatGenerationSettings, ChatGenerationValidationError, ChatMessage, ChatToolChoice,
    ChatToolDefinition, RequestId,
};
use rest_contract::{
    OpenAiResponseInputItemParts, OpenAiResponseInputParts, OpenAiResponseToolChoiceParts,
    OpenAiResponsesRequest, OpenAiResponsesRequestParts, OpenAiResponsesValidationError,
};
use thiserror::Error;

use crate::rest::chronological_instruction::append_instruction;
use crate::rest::tool_result_images::{PendingToolResultImages, chat_image_input};

/// Translates one validated Responses request into the existing worker command.
pub fn translate_openai_responses_request(
    request_id: RequestId,
    request: OpenAiResponsesRequest,
) -> Result<ChatGenerationCommand, OpenAiResponsesTranslationError> {
    let request_parts = request
        .into_parts()
        .map_err(OpenAiResponsesTranslationError::PublicValidation)?;
    translate_openai_responses_request_parts(request_id, request_parts)
}

pub(crate) fn translate_openai_responses_request_parts(
    request_id: RequestId,
    request_parts: OpenAiResponsesRequestParts,
) -> Result<ChatGenerationCommand, OpenAiResponsesTranslationError> {
    let mut chat_messages = Vec::new();
    if let Some(instructions) = request_parts.instructions {
        chat_messages.push(ChatMessage::System {
            content: instructions,
        });
    }
    match request_parts.input {
        OpenAiResponseInputParts::Text(input_text) => chat_messages.push(ChatMessage::User {
            content: input_text,
            images: Vec::new(),
        }),
        OpenAiResponseInputParts::Items(response_input_items) => {
            translate_response_input_items(response_input_items, &mut chat_messages);
        }
    }
    let maximum_output_tokens =
        u16::try_from(request_parts.maximum_output_tokens).map_err(|_| {
            OpenAiResponsesTranslationError::OutputTokenCountTooLarge {
                actual_output_tokens: request_parts.maximum_output_tokens,
            }
        })?;
    let structured_output = request_parts.structured_output;
    let enforced_structured_generation = request_parts.enforced_structured_generation;
    let mut chat_generation_command = ChatGenerationCommand {
        request_id,
        model: request_parts.model,
        messages: chat_messages,
        tools: request_parts
            .tools
            .into_iter()
            .map(|function_tool| {
                let parameters_json = serde_json::to_string(&function_tool.parameters)
                    .map_err(OpenAiResponsesTranslationError::ToolSchemaSerialization)?;
                Ok(ChatToolDefinition {
                    name: function_tool.name,
                    description: function_tool.description,
                    parameters_json,
                })
            })
            .collect::<Result<Vec<_>, OpenAiResponsesTranslationError>>()?,
        tool_choice: match request_parts.tool_choice {
            OpenAiResponseToolChoiceParts::Auto => ChatToolChoice::Auto,
            OpenAiResponseToolChoiceParts::None => ChatToolChoice::None,
        },
        settings: ChatGenerationSettings {
            max_output_tokens: maximum_output_tokens,
            temperature_thousandths: translate_thousandths(
                request_parts.temperature,
                "temperature",
            )?,
            top_p_thousandths: translate_thousandths(request_parts.top_p, "top_p")?,
            // The OpenAI responses surface does not expose a repetition penalty
            // in this change; the model's configured default always applies.
            repetition_penalty_thousandths: None,
            seed: None,
            // Thinking-enabled Qwen otherwise spends max_output_tokens inside reasoning
            // and never emits the JSON object structured output asked for.
            thinking_budget: request_parts
                .thinking_budget
                .map(u16::try_from)
                .transpose()
                .map_err(|_| OpenAiResponsesTranslationError::ThinkingBudgetTooLarge)?,
            reasoning_effort: request_parts
                .reasoning_effort
                .map(crate::rest::openai::chat_translation::translate_reasoning_effort),
        },
        structured_generation: crate::serving::structured_output::ipc_constraint_from_enforced(
            enforced_structured_generation,
        ),
    };
    crate::serving::structured_output::apply_structured_output_instruction(
        &mut chat_generation_command.messages,
        structured_output.as_ref(),
    );
    chat_generation_command
        .validate()
        .map_err(OpenAiResponsesTranslationError::IpcValidation)?;
    Ok(chat_generation_command)
}

#[derive(Default)]
struct PendingAssistantMessage {
    content: String,
    reasoning_content: String,
    tool_calls: Vec<ChatAssistantToolCall>,
}

fn translate_response_input_items(
    response_input_items: Vec<OpenAiResponseInputItemParts>,
    chat_messages: &mut Vec<ChatMessage>,
) {
    let mut pending_assistant_message = PendingAssistantMessage::default();
    let mut pending_tool_result_images = PendingToolResultImages::default();
    for response_input_item in response_input_items {
        pending_tool_result_images
            .end_run_before(response_input_item.is_tool_result(), chat_messages);
        match response_input_item {
            OpenAiResponseInputItemParts::SystemMessage { content }
            | OpenAiResponseInputItemParts::DeveloperMessage { content } => {
                flush_pending_assistant_message(chat_messages, &mut pending_assistant_message);
                append_instruction(chat_messages, &content);
            }
            OpenAiResponseInputItemParts::UserMessage { content, images } => {
                flush_pending_assistant_message(chat_messages, &mut pending_assistant_message);
                chat_messages.push(ChatMessage::User {
                    content,
                    images: images.into_iter().map(chat_image_input).collect(),
                });
            }
            OpenAiResponseInputItemParts::AssistantMessage { content } => {
                pending_assistant_message.content.push_str(&content);
            }
            OpenAiResponseInputItemParts::Reasoning { content } => {
                pending_assistant_message
                    .reasoning_content
                    .push_str(&content);
            }
            OpenAiResponseInputItemParts::FunctionCall {
                call_id,
                name,
                arguments_json,
            } => pending_assistant_message
                .tool_calls
                .push(ChatAssistantToolCall {
                    id: call_id,
                    function: ChatAssistantToolFunction {
                        name,
                        arguments_json,
                    },
                }),
            OpenAiResponseInputItemParts::FunctionCallOutput {
                call_id,
                output,
                images,
            } => {
                flush_pending_assistant_message(chat_messages, &mut pending_assistant_message);
                pending_tool_result_images.hold(images);
                chat_messages.push(ChatMessage::Tool {
                    tool_call_id: call_id,
                    content: output,
                });
            }
        }
    }
    pending_tool_result_images.flush_into(chat_messages);
    flush_pending_assistant_message(chat_messages, &mut pending_assistant_message);
}

fn flush_pending_assistant_message(
    chat_messages: &mut Vec<ChatMessage>,
    pending_assistant_message: &mut PendingAssistantMessage,
) {
    if pending_assistant_message.content.is_empty()
        && pending_assistant_message.reasoning_content.is_empty()
        && pending_assistant_message.tool_calls.is_empty()
    {
        return;
    }
    chat_messages.push(ChatMessage::Assistant {
        content: take_non_empty_string(&mut pending_assistant_message.content),
        reasoning_content: take_non_empty_string(&mut pending_assistant_message.reasoning_content),
        tool_calls: std::mem::take(&mut pending_assistant_message.tool_calls),
    });
}

fn take_non_empty_string(string_content: &mut String) -> Option<String> {
    if string_content.is_empty() {
        None
    } else {
        Some(std::mem::take(string_content))
    }
}

fn translate_thousandths(
    sampling_parameter: Option<f32>,
    parameter_name: &'static str,
) -> Result<Option<u16>, OpenAiResponsesTranslationError> {
    let Some(sampling_parameter) = sampling_parameter else {
        return Ok(None);
    };
    let scaled_sampling_parameter = sampling_parameter * 1_000.0;
    let rounded_sampling_parameter = scaled_sampling_parameter.round();
    if (scaled_sampling_parameter - rounded_sampling_parameter).abs() > 0.000_1 {
        return Err(
            OpenAiResponsesTranslationError::SamplingPrecisionUnsupported {
                parameter_name,
                requested_value: sampling_parameter,
            },
        );
    }
    u16::try_from(rounded_sampling_parameter as u32)
        .map(Some)
        .map_err(
            |_| OpenAiResponsesTranslationError::SamplingPrecisionUnsupported {
                parameter_name,
                requested_value: sampling_parameter,
            },
        )
}

#[derive(Debug, Error)]
pub enum OpenAiResponsesTranslationError {
    #[error("OpenAI Responses request validation failed: {0}")]
    PublicValidation(#[source] OpenAiResponsesValidationError),
    #[error("OpenAI Responses output token count {actual_output_tokens} does not fit IPC")]
    OutputTokenCountTooLarge { actual_output_tokens: u32 },
    #[error("{parameter_name} value {requested_value} cannot be represented in thousandths")]
    SamplingPrecisionUnsupported {
        parameter_name: &'static str,
        requested_value: f32,
    },
    #[error("Responses function-tool schema could not be serialized: {0}")]
    ToolSchemaSerialization(#[source] serde_json::Error),
    #[error("translated Responses IPC command failed validation: {0}")]
    IpcValidation(#[source] ChatGenerationValidationError),
    #[error("thinking_budget does not fit the worker representation")]
    ThinkingBudgetTooLarge,
}
