use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationCommand,
    ChatGenerationSettings, ChatGenerationValidationError, ChatImageInput, ChatMessage,
    ChatPinnedPrefixBreakpoint, ChatToolChoice, ChatToolDefinition, RequestId,
};
use rest_contract::{
    OpenAiChatCompletionRequest, OpenAiChatCompletionRequestParts,
    OpenAiChatCompletionValidationError, OpenAiChatMessageParts, OpenAiToolChoiceMode,
    OpenAiToolDefinitionParts,
};
use thiserror::Error;

use crate::rest::reasoning_effort::translate_reasoning_effort;
use crate::rest::tool_result_images::{PendingToolResultImages, chat_image_input};

const CHRONOLOGICAL_SYSTEM_UPDATE_OPENING_TAG: &str = "<system-update>\n";
const CHRONOLOGICAL_SYSTEM_UPDATE_CLOSING_TAG: &str = "\n</system-update>";

/// Translates one validated public OpenAI Chat Completions request into independent IPC data.
pub fn translate_openai_chat_completion_request(
    request_id: RequestId,
    request: OpenAiChatCompletionRequest,
) -> Result<ChatGenerationCommand, OpenAiChatTranslationError> {
    let request_parts = request
        .into_parts()
        .map_err(OpenAiChatTranslationError::PublicValidation)?;
    translate_openai_chat_completion_request_parts(request_id, request_parts)
}

pub(crate) fn translate_openai_chat_completion_request_parts(
    request_id: RequestId,
    request_parts: OpenAiChatCompletionRequestParts,
) -> Result<ChatGenerationCommand, OpenAiChatTranslationError> {
    let OpenAiChatCompletionRequestParts {
        model,
        messages,
        tools,
        tool_choice,
        maximum_output_tokens,
        requested_maximum_output_tokens: _,
        temperature,
        top_p,
        seed,
        thinking_budget,
        is_thinking_budget_effort_fallback,
        reasoning_effort,
        preserve_thinking,
        reasoning_excluded: _,
        stream: _,
        includes_usage_in_stream: _,
        structured_output,
        enforced_structured_generation,
        pin_tools_prefix,
        pinned_message_indices,
    } = request_parts;
    let maximum_output_tokens = u16::try_from(maximum_output_tokens).map_err(|_| {
        OpenAiChatTranslationError::OutputTokenCountTooLarge {
            actual_output_tokens: maximum_output_tokens,
        }
    })?;
    let thinking_budget = thinking_budget
        .map(u16::try_from)
        .transpose()
        .map_err(|_| OpenAiChatTranslationError::ThinkingBudgetTooLarge)?;
    let (translated_messages, pinned_prefix_breakpoints) = resolve_messages_and_breakpoints(
        messages,
        !tools.is_empty(),
        pin_tools_prefix,
        &pinned_message_indices,
    );
    let chat_generation_command = ChatGenerationCommand {
        request_id,
        model,
        messages: translated_messages,
        tools: translate_tools(tools),
        tool_choice: translate_tool_choice(tool_choice)?,
        settings: ChatGenerationSettings {
            max_output_tokens: maximum_output_tokens,
            temperature_thousandths: translate_thousandths(temperature, "temperature")?,
            top_p_thousandths: translate_thousandths(top_p, "top_p")?,
            // The OpenAI chat surface does not expose a repetition penalty in
            // this change; the model's configured default always applies.
            repetition_penalty_thousandths: None,
            seed,
            thinking_budget,
            is_thinking_budget_effort_fallback,
            reasoning_effort: reasoning_effort.map(translate_reasoning_effort),
            preserve_thinking,
            pinned_prefix_breakpoints,
        },
        structured_generation: None,
    };
    crate::serving::structured_output::finalize_structured_chat_command(
        chat_generation_command,
        enforced_structured_generation,
        structured_output.as_ref(),
    )
    .map_err(OpenAiChatTranslationError::IpcValidation)
}

fn resolve_messages_and_breakpoints(
    messages: Vec<OpenAiChatMessageParts>,
    has_tools: bool,
    pin_tools_prefix: bool,
    pinned_message_indices: &[usize],
) -> (Vec<ChatMessage>, Vec<ChatPinnedPrefixBreakpoint>) {
    let has_preamble = has_tools
        || matches!(
            messages.first(),
            Some(OpenAiChatMessageParts::System { .. })
        );
    let (translated_messages, mut pinned_prefix_breakpoints) =
        translate_messages_with_breakpoints(messages, pinned_message_indices);
    if pin_tools_prefix && has_preamble {
        pinned_prefix_breakpoints.push(ChatPinnedPrefixBreakpoint::ToolsPreamble);
    }
    (
        translated_messages,
        crate::rest::anthropic::messages_translation::normalize_pinned_prefix_breakpoints(
            pinned_prefix_breakpoints,
        ),
    )
}

fn translate_messages_with_breakpoints(
    messages: Vec<OpenAiChatMessageParts>,
    pinned_message_indices: &[usize],
) -> (Vec<ChatMessage>, Vec<ChatPinnedPrefixBreakpoint>) {
    let mut translated_chat_messages = Vec::with_capacity(messages.len());
    let mut pending_tool_result_images = PendingToolResultImages::default();
    let mut pinned_prefix_breakpoints = Vec::new();
    for (source_message_index, openai_chat_message) in messages.into_iter().enumerate() {
        pending_tool_result_images.end_run_before(
            openai_chat_message.is_tool_result(),
            &mut translated_chat_messages,
        );
        match openai_chat_message {
            OpenAiChatMessageParts::System {
                content: system_message_content,
            } => {
                if translated_chat_messages.is_empty() {
                    translated_chat_messages.push(ChatMessage::System {
                        content: system_message_content,
                    });
                } else {
                    append_chronological_system_update(
                        &mut translated_chat_messages,
                        &system_message_content,
                    );
                }
            }
            OpenAiChatMessageParts::User {
                content: user_message_content,
                images: user_message_images,
            } => translated_chat_messages.push(ChatMessage::User {
                content: user_message_content,
                images: translate_images(user_message_images),
            }),
            OpenAiChatMessageParts::Assistant {
                content: assistant_message_content,
                reasoning_content: assistant_reasoning_content,
                tool_calls: assistant_tool_calls,
            } => translated_chat_messages.push(ChatMessage::Assistant {
                content: assistant_message_content,
                reasoning_content: assistant_reasoning_content,
                tool_calls: assistant_tool_calls
                    .into_iter()
                    .map(|assistant_tool_call| ChatAssistantToolCall {
                        id: assistant_tool_call.id,
                        function: ChatAssistantToolFunction {
                            name: assistant_tool_call.name,
                            arguments_json: assistant_tool_call.arguments_json,
                        },
                    })
                    .collect(),
            }),
            OpenAiChatMessageParts::Tool {
                tool_call_id,
                content: tool_result_content,
                images: tool_result_images,
            } => {
                pending_tool_result_images.hold(tool_result_images);
                translated_chat_messages.push(ChatMessage::Tool {
                    tool_call_id,
                    content: tool_result_content,
                });
            }
        }
        if pinned_message_indices.contains(&source_message_index) {
            crate::rest::anthropic::messages_translation::record_last_message_breakpoint(
                &translated_chat_messages,
                &mut pinned_prefix_breakpoints,
            );
        }
    }
    pending_tool_result_images.flush_into(&mut translated_chat_messages);
    (translated_chat_messages, pinned_prefix_breakpoints)
}

fn append_chronological_system_update(
    translated_chat_messages: &mut Vec<ChatMessage>,
    system_update_content: &str,
) {
    if let Some(ChatMessage::User {
        content: prior_user_message_content,
        ..
    }) = translated_chat_messages.last_mut()
    {
        prior_user_message_content.push('\n');
        append_escaped_chronological_system_update(
            prior_user_message_content,
            system_update_content,
        );
        return;
    }

    let mut chronological_user_update_content = String::with_capacity(system_update_content.len());
    append_escaped_chronological_system_update(
        &mut chronological_user_update_content,
        system_update_content,
    );
    translated_chat_messages.push(ChatMessage::User {
        content: chronological_user_update_content,
        images: Vec::new(),
    });
}

fn append_escaped_chronological_system_update(
    chronological_user_update_content: &mut String,
    system_update_content: &str,
) {
    chronological_user_update_content.push_str(CHRONOLOGICAL_SYSTEM_UPDATE_OPENING_TAG);
    for system_update_character in system_update_content.chars() {
        match system_update_character {
            '&' => chronological_user_update_content.push_str("&amp;"),
            '<' => chronological_user_update_content.push_str("&lt;"),
            '>' => chronological_user_update_content.push_str("&gt;"),
            _ => chronological_user_update_content.push(system_update_character),
        }
    }
    chronological_user_update_content.push_str(CHRONOLOGICAL_SYSTEM_UPDATE_CLOSING_TAG);
}

fn translate_images(images: Vec<rest_contract::DecodedImageInput>) -> Vec<ChatImageInput> {
    images.into_iter().map(chat_image_input).collect()
}

fn translate_tools(tools: Vec<OpenAiToolDefinitionParts>) -> Vec<ChatToolDefinition> {
    tools
        .into_iter()
        .map(|tool| ChatToolDefinition {
            name: tool.name,
            description: tool.description,
            parameters_json: tool.parameters_json,
        })
        .collect()
}

fn translate_tool_choice(
    tool_choice: OpenAiToolChoiceMode,
) -> Result<ChatToolChoice, OpenAiChatTranslationError> {
    match tool_choice {
        OpenAiToolChoiceMode::Auto => Ok(ChatToolChoice::Auto),
        OpenAiToolChoiceMode::None => Ok(ChatToolChoice::None),
        OpenAiToolChoiceMode::Required => {
            Err(OpenAiChatTranslationError::UnsupportedToolChoice { mode: "required" })
        }
        OpenAiToolChoiceMode::Function { .. } => {
            Err(OpenAiChatTranslationError::UnsupportedToolChoice { mode: "function" })
        }
    }
}

fn translate_thousandths(
    sampling_parameter: Option<f32>,
    parameter_name: &'static str,
) -> Result<Option<u16>, OpenAiChatTranslationError> {
    crate::rest::reasoning_effort::translate_sampling_thousandths(sampling_parameter).map_err(
        |requested_value| OpenAiChatTranslationError::SamplingPrecisionUnsupported {
            parameter_name,
            requested_value,
        },
    )
}

/// A typed failure while translating public OpenAI data into the worker protocol.
#[derive(Debug, Error)]
pub enum OpenAiChatTranslationError {
    /// Public validation rejected the caller's OpenAI-compatible request.
    #[error("OpenAI chat request validation failed: {0}")]
    PublicValidation(#[source] OpenAiChatCompletionValidationError),
    /// The public generated-token budget did not fit the IPC representation.
    #[error("OpenAI output token count {actual_output_tokens} does not fit the IPC representation")]
    OutputTokenCountTooLarge { actual_output_tokens: u32 },
    /// The thinking-budget token count did not fit the IPC representation.
    #[error("thinking_budget exceeds the maximum representable token count")]
    ThinkingBudgetTooLarge,
    /// The public floating-point sampling value cannot be represented exactly in thousandths.
    #[error("{parameter_name} value {requested_value} cannot be represented in thousandths")]
    SamplingPrecisionUnsupported {
        parameter_name: &'static str,
        requested_value: f32,
    },
    /// A requested tool policy passed through an invalid caller path.
    #[error("tool choice mode '{mode}' is unsupported")]
    UnsupportedToolChoice { mode: &'static str },
    /// The translated data did not meet independent worker IPC bounds.
    #[error("translated chat IPC command failed validation: {0}")]
    IpcValidation(#[source] ChatGenerationValidationError),
}
