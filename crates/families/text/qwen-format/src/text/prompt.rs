#[cfg(test)]
pub(super) mod tests;

use ipc_protocol::{
    ChatAssistantToolCall, ChatMessage, ChatPinnedPrefixBreakpoint, ChatToolDefinition,
};
use serde_json::Value;
use thiserror::Error;

use super::template_safe_content;

const IM_END: &str = "<|im_end|>";
const IM_START: &str = "<|im_start|>";
const THINK_END: &str = "</think>";
const THINK_START: &str = "<think>";
const TOOL_CALL_END: &str = "</tool_call>";
const TOOL_CALL_START: &str = "<tool_call>";
const TOOL_RESPONSE_END: &str = "</tool_response>";
const TOOL_RESPONSE_START: &str = "<tool_response>";
const TOOLS_END: &str = "</tools>";
const TOOLS_START: &str = "<tools>";

const VISION_END: &str = "<|vision_end|>";
const VISION_START: &str = "<|vision_start|>";
const IMAGE_PAD: &str = "<|image_pad|>";

const TOOL_INSTRUCTIONS: &str = r#"

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"#;

/// Renders the pinned Qwen3.5 text chat template without executing model-provided Jinja.
#[derive(Debug)]
pub struct Qwen3_5PromptRenderer;

impl Qwen3_5PromptRenderer {
    /// Renders bounded typed chat history and the exact generation prefix for Qwen3.5.
    ///
    /// `image_token_counts_per_message` carries one `Vec<usize>` per message in
    /// `messages`, where each element is the number of `<|image_pad|>` tokens
    /// for one image after spatial merge (on `User` or `Tool` messages). Empty
    /// for text-only messages.
    pub fn render(
        messages: &[ChatMessage],
        tools: &[ChatToolDefinition],
        enable_thinking: bool,
        image_token_counts_per_message: &[Vec<usize>],
    ) -> Result<String, Qwen3_5PromptError> {
        Self::render_with_control_span(
            messages,
            tools,
            enable_thinking,
            image_token_counts_per_message,
        )
        .map(Qwen3_5RenderedPrompt::into_string)
    }

    /// Renders the prompt and identifies the leading system-and-tool span that
    /// the target model must process through ordinary full prefill.
    pub fn render_with_control_span(
        messages: &[ChatMessage],
        tools: &[ChatToolDefinition],
        enable_thinking: bool,
        image_token_counts_per_message: &[Vec<usize>],
    ) -> Result<Qwen3_5RenderedPrompt, Qwen3_5PromptError> {
        Self::render_with_control_span_and_breakpoints(
            messages,
            tools,
            enable_thinking,
            image_token_counts_per_message,
            &[],
        )
        .map(|(rendered_prompt, _byte_breakpoints)| rendered_prompt)
    }

    /// Renders the prompt and records byte offsets corresponding to requested
    /// `pinned_prefix_breakpoints` right after each `<|im_end|>\n` boundary.
    pub fn render_with_control_span_and_breakpoints(
        messages: &[ChatMessage],
        tools: &[ChatToolDefinition],
        enable_thinking: bool,
        image_token_counts_per_message: &[Vec<usize>],
        pinned_prefix_breakpoints: &[ChatPinnedPrefixBreakpoint],
    ) -> Result<(Qwen3_5RenderedPrompt, Vec<usize>), Qwen3_5PromptError> {
        if messages.is_empty() {
            return Err(Qwen3_5PromptError::MissingMessages);
        }

        let mut rendered_prompt = String::new();
        let mut byte_breakpoints = Vec::new();
        let pin_tools_preamble =
            pinned_prefix_breakpoints.contains(&ChatPinnedPrefixBreakpoint::ToolsPreamble);
        let has_initial_system_message =
            matches!(messages.first(), Some(ChatMessage::System { .. }));
        if tools.is_empty() {
            if let Some(ChatMessage::System { content }) = messages.first() {
                append_chat_message(&mut rendered_prompt, "system", content.trim());
            }
        } else {
            render_tool_system_preamble(&mut rendered_prompt, messages.first(), tools)?;
        }
        if pin_tools_preamble && (!tools.is_empty() || has_initial_system_message) {
            byte_breakpoints.push(rendered_prompt.len());
        }
        for (message_index, message) in messages.iter().enumerate() {
            let image_token_counts = image_token_counts_per_message
                .get(message_index)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            render_qwen3_5_message(
                &mut rendered_prompt,
                messages,
                message_index,
                message,
                has_initial_system_message,
                image_token_counts,
            )?;
            let is_message_breakpoint = pinned_prefix_breakpoints.iter().any(|breakpoint| {
                matches!(
                    breakpoint,
                    ChatPinnedPrefixBreakpoint::MessageEnd { message_index: target_index }
                        if usize::from(*target_index) == message_index
                )
            });
            if is_message_breakpoint && rendered_prompt.ends_with('\n') {
                byte_breakpoints.push(rendered_prompt.len());
            }
        }

        rendered_prompt.push_str(IM_START);
        rendered_prompt.push_str("assistant\n");
        // Thinking windows open and close under budget control only; callers
        // cannot seed their own content into them (migration decision record).
        rendered_prompt.push_str(THINK_START);
        rendered_prompt.push('\n');
        if !enable_thinking {
            rendered_prompt.push('\n');
            rendered_prompt.push_str(THINK_END);
            rendered_prompt.push_str("\n\n");
        }
        byte_breakpoints.sort_unstable();
        byte_breakpoints.dedup();
        Ok((Qwen3_5RenderedPrompt { rendered_prompt }, byte_breakpoints))
    }

    /// Renders server-generated feedback after a malformed model tool call, then reopens assistant generation.
    #[must_use]
    pub fn render_model_visible_correction(correction_text: &str, enable_thinking: bool) -> String {
        let mut rendered_correction = String::new();
        rendered_correction.push_str(IM_END);
        rendered_correction.push('\n');
        rendered_correction.push_str(IM_START);
        rendered_correction.push_str("user\n");
        rendered_correction.push_str(TOOL_RESPONSE_START);
        rendered_correction.push('\n');
        template_safe_content::append_template_safe_content(
            &mut rendered_correction,
            correction_text.trim(),
        );
        rendered_correction.push('\n');
        rendered_correction.push_str(TOOL_RESPONSE_END);
        rendered_correction.push_str(IM_END);
        rendered_correction.push('\n');
        rendered_correction.push_str(IM_START);
        rendered_correction.push_str("assistant\n");
        rendered_correction.push_str(THINK_START);
        rendered_correction.push('\n');
        if !enable_thinking {
            rendered_correction.push('\n');
            rendered_correction.push_str(THINK_END);
            rendered_correction.push_str("\n\n");
        }
        rendered_correction
    }
}

/// One prompt rendered in the model's chat-template format.
#[derive(Debug)]
pub struct Qwen3_5RenderedPrompt {
    rendered_prompt: String,
}

impl Qwen3_5RenderedPrompt {
    /// Returns the complete prompt text supplied to tokenization.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.rendered_prompt
    }

    #[must_use]
    fn into_string(self) -> String {
        self.rendered_prompt
    }
}

fn render_qwen3_5_message(
    rendered_prompt: &mut String,
    messages: &[ChatMessage],
    message_index: usize,
    message: &ChatMessage,
    has_initial_system_message: bool,
    image_token_counts: &[usize],
) -> Result<(), Qwen3_5PromptError> {
    match message {
        ChatMessage::System { .. } if message_index == 0 && has_initial_system_message => {}
        ChatMessage::System { .. } => {
            return Err(Qwen3_5PromptError::SystemMessageMustBeFirst);
        }
        ChatMessage::User { content, .. } => {
            rendered_prompt.push_str(IM_START);
            rendered_prompt.push_str("user\n");
            append_vision_markers(rendered_prompt, image_token_counts);
            template_safe_content::append_template_safe_content(rendered_prompt, content.trim());
            rendered_prompt.push_str(IM_END);
            rendered_prompt.push('\n');
        }
        ChatMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => render_assistant_message(
            rendered_prompt,
            content.as_deref().unwrap_or_default(),
            reasoning_content.as_deref().unwrap_or_default(),
            tool_calls,
        )?,
        ChatMessage::Tool { content, .. } => render_tool_response(
            rendered_prompt,
            messages,
            message_index,
            content.trim(),
            image_token_counts,
        ),
    }
    Ok(())
}

fn append_vision_markers(rendered_prompt: &mut String, image_token_counts: &[usize]) {
    for &per_image_token_count in image_token_counts {
        rendered_prompt.push_str(VISION_START);
        for _ in 0..per_image_token_count {
            rendered_prompt.push_str(IMAGE_PAD);
        }
        rendered_prompt.push_str(VISION_END);
    }
}

fn render_tool_system_preamble(
    rendered_prompt: &mut String,
    first_message: Option<&ChatMessage>,
    tools: &[ChatToolDefinition],
) -> Result<(), Qwen3_5PromptError> {
    rendered_prompt.push_str(IM_START);
    rendered_prompt.push_str("system\n# Tools\n\nYou have access to the following functions:\n\n");
    rendered_prompt.push_str(TOOLS_START);
    for tool in tools {
        rendered_prompt.push('\n');
        template_safe_content::append_template_safe_content(
            rendered_prompt,
            &render_tool_definition(tool)?,
        );
    }
    rendered_prompt.push('\n');
    rendered_prompt.push_str(TOOLS_END);
    rendered_prompt.push_str(TOOL_INSTRUCTIONS);
    if let Some(ChatMessage::System { content }) = first_message {
        let trimmed_system_content = content.trim();
        if !trimmed_system_content.is_empty() {
            rendered_prompt.push_str("\n\n");
            template_safe_content::append_template_safe_content(
                rendered_prompt,
                trimmed_system_content,
            );
        }
    }
    rendered_prompt.push_str(IM_END);
    rendered_prompt.push('\n');
    Ok(())
}

fn render_assistant_message(
    rendered_prompt: &mut String,
    content: &str,
    reasoning_content: &str,
    tool_calls: &[ChatAssistantToolCall],
) -> Result<(), Qwen3_5PromptError> {
    let trimmed_content = content.trim();
    rendered_prompt.push_str(IM_START);
    rendered_prompt.push_str("assistant\n");
    rendered_prompt.push_str(THINK_START);
    rendered_prompt.push('\n');
    template_safe_content::append_template_safe_content(rendered_prompt, reasoning_content.trim());
    rendered_prompt.push('\n');
    rendered_prompt.push_str(THINK_END);
    rendered_prompt.push_str("\n\n");
    template_safe_content::append_template_safe_content(rendered_prompt, trimmed_content);

    for (tool_call_index, tool_call) in tool_calls.iter().enumerate() {
        if tool_call_index == 0 && !trimmed_content.is_empty() {
            rendered_prompt.push_str("\n\n");
        } else if tool_call_index > 0 {
            rendered_prompt.push('\n');
        }
        render_assistant_tool_call(rendered_prompt, tool_call)?;
    }
    rendered_prompt.push_str(IM_END);
    rendered_prompt.push('\n');
    Ok(())
}

fn render_assistant_tool_call(
    rendered_prompt: &mut String,
    tool_call: &ChatAssistantToolCall,
) -> Result<(), Qwen3_5PromptError> {
    // History is a fidelity path, never a validation gate. The output parser
    // fail-opens malformed model tool calls to the harness, and clients replay
    // that history verbatim, so arguments here can be anything the model or a
    // third-party client produced. Render best-effort and let the model
    // observe and correct its own malformed call; never strand the request.
    let Ok(serde_json::Value::Object(argument_values)) =
        serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments_json)
    else {
        rendered_prompt.push_str(TOOL_CALL_START);
        rendered_prompt.push('\n');
        rendered_prompt.push_str("<function=");
        template_safe_content::append_template_safe_content(
            rendered_prompt,
            &tool_call.function.name,
        );
        rendered_prompt.push_str(">\n");
        template_safe_content::append_template_safe_content(
            rendered_prompt,
            &tool_call.function.arguments_json,
        );
        rendered_prompt.push_str("\n</function>\n");
        rendered_prompt.push_str(TOOL_CALL_END);
        return Ok(());
    };

    rendered_prompt.push_str(TOOL_CALL_START);
    rendered_prompt.push('\n');
    rendered_prompt.push_str("<function=");
    template_safe_content::append_template_safe_content(rendered_prompt, &tool_call.function.name);
    rendered_prompt.push_str(">\n");
    for (argument_name, argument_value) in argument_values {
        rendered_prompt.push_str("<parameter=");
        template_safe_content::append_template_safe_content(rendered_prompt, &argument_name);
        rendered_prompt.push_str(">\n");
        template_safe_content::append_template_safe_content(
            rendered_prompt,
            &render_parameter_value(&argument_value)?,
        );
        rendered_prompt.push_str("\n</parameter>\n");
    }
    rendered_prompt.push_str("</function>\n");
    rendered_prompt.push_str(TOOL_CALL_END);
    Ok(())
}

fn render_tool_response(
    rendered_prompt: &mut String,
    messages: &[ChatMessage],
    message_index: usize,
    content: &str,
    image_token_counts: &[usize],
) {
    let has_prior_tool_message = message_index
        .checked_sub(1)
        .and_then(|prior_index| messages.get(prior_index))
        .is_some_and(|prior_message| matches!(prior_message, ChatMessage::Tool { .. }));
    if !has_prior_tool_message {
        rendered_prompt.push_str(IM_START);
        rendered_prompt.push_str("user");
    }
    rendered_prompt.push('\n');
    rendered_prompt.push_str(TOOL_RESPONSE_START);
    rendered_prompt.push('\n');
    // Match the reference Qwen3.5 template: render tool-result images directly
    // inside `<tool_response>` so each image stays attributed to the tool call
    // that produced it (issue #2320).
    append_vision_markers(rendered_prompt, image_token_counts);
    template_safe_content::append_template_safe_content(rendered_prompt, content);
    rendered_prompt.push('\n');
    rendered_prompt.push_str(TOOL_RESPONSE_END);

    let next_message_is_tool = messages
        .get(message_index.saturating_add(1))
        .is_some_and(|next_message| matches!(next_message, ChatMessage::Tool { .. }));
    if !next_message_is_tool {
        rendered_prompt.push_str(IM_END);
        rendered_prompt.push('\n');
    }
}

pub(super) fn render_tool_definition(
    tool: &ChatToolDefinition,
) -> Result<String, Qwen3_5PromptError> {
    let parameters = serde_json::from_str::<Value>(&tool.parameters_json).map_err(|source| {
        Qwen3_5PromptError::InvalidToolParameters {
            function_name: tool.name.clone(),
            source,
        }
    })?;
    let function_name_json = serde_json::to_string(&tool.name).map_err(|source| {
        Qwen3_5PromptError::SerializeToolDefinition {
            function_name: tool.name.clone(),
            source,
        }
    })?;
    let parameters_json = serde_json::to_string(&parameters).map_err(|source| {
        Qwen3_5PromptError::SerializeToolDefinition {
            function_name: tool.name.clone(),
            source,
        }
    })?;
    let description_json = tool
        .description
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|source| Qwen3_5PromptError::SerializeToolDefinition {
            function_name: tool.name.clone(),
            source,
        })?;

    let mut rendered_tool =
        format!("{{\"type\":\"function\",\"function\":{{\"name\":{function_name_json}");
    if let Some(description_json) = description_json {
        rendered_tool.push_str(",\"description\":");
        rendered_tool.push_str(&description_json);
    }
    rendered_tool.push_str(",\"parameters\":");
    rendered_tool.push_str(&parameters_json);
    rendered_tool.push_str("}}");
    Ok(rendered_tool)
}

pub(super) fn render_parameter_value(
    parameter_value: &Value,
) -> Result<String, Qwen3_5PromptError> {
    match parameter_value {
        Value::String(string_value) => Ok(string_value.clone()),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => {
            serde_json::to_string(parameter_value)
                .map_err(Qwen3_5PromptError::SerializeToolArgument)
        }
    }
}

fn append_chat_message(rendered_prompt: &mut String, role: &str, content: &str) {
    rendered_prompt.push_str(IM_START);
    rendered_prompt.push_str(role);
    rendered_prompt.push('\n');
    template_safe_content::append_template_safe_content(rendered_prompt, content);
    rendered_prompt.push_str(IM_END);
    rendered_prompt.push('\n');
}

/// A typed error while reproducing the reviewed Qwen3.5 text template.
#[derive(Debug, Error)]
pub enum Qwen3_5PromptError {
    /// At least one user query or tool-response sequence is required by the template.
    #[error("Qwen3.5 prompt rendering requires at least one message")]
    MissingMessages,
    /// Only the first chat message may use the system role.
    #[error("Qwen3.5 system messages must be the first conversation message")]
    SystemMessageMustBeFirst,
    /// Historical assistant tool arguments were not valid JSON.
    #[error("assistant tool arguments for '{function_name}' are not valid JSON")]
    InvalidToolArguments {
        /// Function name that supplied invalid JSON.
        function_name: String,
        /// JSON parser failure.
        #[source]
        source: serde_json::Error,
    },
    /// Historical assistant tool arguments were valid JSON but not an object.
    #[error("assistant tool arguments for '{function_name}' must be a JSON object")]
    ToolArgumentsMustBeObject {
        /// Function name that supplied a non-object argument document.
        function_name: String,
    },
    /// A declared tool schema was not valid JSON.
    #[error("tool parameters for '{function_name}' are not valid JSON")]
    InvalidToolParameters {
        /// Function name that supplied invalid JSON.
        function_name: String,
        /// JSON parser failure.
        #[source]
        source: serde_json::Error,
    },
    /// A reviewed tool definition could not serialize.
    #[error("tool definition for '{function_name}' could not serialize")]
    SerializeToolDefinition {
        /// Function name that failed serialization.
        function_name: String,
        /// JSON serialization failure.
        #[source]
        source: serde_json::Error,
    },
    /// One tool argument could not serialize to its template representation.
    #[error("tool argument could not serialize")]
    SerializeToolArgument(#[source] serde_json::Error),
}
