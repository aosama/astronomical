//! Renders a conversation as the text the pack's chat template produces.
//!
//! The template is the authority; `prompt_tests` renders the same
//! conversations through it and compares. Tools, tool results and images
//! are refused until their slices land (issue #2772).

use ipc_protocol::{ChatGenerationCommand, ChatMessage};

use super::control_tokens::{
    END_OF_MESSAGE, END_OF_SAMPLING, MODEL_MESSAGE, SYSTEM_MESSAGE, TEXT_CONTENT, THINKING_CONTENT,
    USER_MESSAGE,
};

/// How hard the model is asked to think, on the template's own scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ThinkingEffort {
    /// The template's default when a request names no effort.
    High,
    /// A request that allows no reasoning tokens.
    None,
}

impl ThinkingEffort {
    /// A thinking budget of zero asks for no reasoning; anything else keeps
    /// the template's default.
    pub(crate) fn for_thinking_budget(thinking_budget: Option<u16>) -> Self {
        match thinking_budget {
            Some(0) => Self::None,
            Some(_) | None => Self::High,
        }
    }

    /// The level as the template prints it.
    fn level(self) -> &'static str {
        match self {
            Self::High => "0.9",
            Self::None => "0",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum InklingPromptRefusal {
    #[error("this model does not accept images yet")]
    Images,
    #[error("this model does not accept tools yet")]
    Tools,
}

pub(crate) fn render_prompt(
    chat_generation_command: &ChatGenerationCommand,
    thinking_effort: ThinkingEffort,
) -> Result<String, InklingPromptRefusal> {
    if !chat_generation_command.tools.is_empty() {
        return Err(InklingPromptRefusal::Tools);
    }
    let mut rendered_prompt = String::new();
    let mut effort_is_stated = false;
    for chat_message in &chat_generation_command.messages {
        // The effort follows the leading system messages and comes before
        // the first message of any other role.
        if !effort_is_stated && !matches!(chat_message, ChatMessage::System { .. }) {
            append_thinking_effort(&mut rendered_prompt, thinking_effort);
            effort_is_stated = true;
        }
        append_message(&mut rendered_prompt, chat_message)?;
    }
    if !effort_is_stated {
        append_thinking_effort(&mut rendered_prompt, thinking_effort);
    }
    Ok(rendered_prompt)
}

fn append_thinking_effort(rendered_prompt: &mut String, thinking_effort: ThinkingEffort) {
    rendered_prompt.push_str(SYSTEM_MESSAGE);
    rendered_prompt.push_str(TEXT_CONTENT);
    rendered_prompt.push_str("Thinking effort level: ");
    rendered_prompt.push_str(thinking_effort.level());
    rendered_prompt.push_str(END_OF_MESSAGE);
}

fn append_message(
    rendered_prompt: &mut String,
    chat_message: &ChatMessage,
) -> Result<(), InklingPromptRefusal> {
    match chat_message {
        ChatMessage::System { content } => {
            append_content(rendered_prompt, SYSTEM_MESSAGE, TEXT_CONTENT, content);
        }
        ChatMessage::User { content, images } => {
            if !images.is_empty() {
                return Err(InklingPromptRefusal::Images);
            }
            append_content(rendered_prompt, USER_MESSAGE, TEXT_CONTENT, content);
        }
        ChatMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => {
            if !tool_calls.is_empty() {
                return Err(InklingPromptRefusal::Tools);
            }
            append_assistant_turn(
                rendered_prompt,
                content.as_deref(),
                reasoning_content.as_deref(),
            );
        }
        ChatMessage::Tool { .. } => return Err(InklingPromptRefusal::Tools),
    }
    Ok(())
}

/// An earlier reply: its reasoning, when it had any, then its text, then
/// the token that ended it. A turn with neither still gets an empty text
/// message, as the template writes one.
fn append_assistant_turn(
    rendered_prompt: &mut String,
    content: Option<&str>,
    reasoning_content: Option<&str>,
) {
    let reasoning = reasoning_content.unwrap_or_default();
    if !reasoning.is_empty() {
        append_content(rendered_prompt, MODEL_MESSAGE, THINKING_CONTENT, reasoning);
    }
    if let Some(text) = content
        && (!text.is_empty() || reasoning.is_empty())
    {
        append_content(rendered_prompt, MODEL_MESSAGE, TEXT_CONTENT, text);
    }
    rendered_prompt.push_str(END_OF_SAMPLING);
}

fn append_content(
    rendered_prompt: &mut String,
    role_token: &str,
    content_token: &str,
    untrusted_content: &str,
) {
    rendered_prompt.push_str(role_token);
    rendered_prompt.push_str(content_token);
    append_without_control_tokens(rendered_prompt, untrusted_content);
    rendered_prompt.push_str(END_OF_MESSAGE);
}

/// Every control token starts `<|`. Content that contains that pair would be
/// tokenized as structure, letting a message close itself and open another,
/// so the pair is broken while every other less-than sign is kept.
fn append_without_control_tokens(rendered_prompt: &mut String, untrusted_content: &str) {
    let mut remaining_content = untrusted_content;
    while let Some(marker_offset) = remaining_content.find("<|") {
        rendered_prompt.push_str(&remaining_content[..marker_offset]);
        rendered_prompt.push_str("&lt;|");
        remaining_content = &remaining_content[marker_offset + 2..];
    }
    rendered_prompt.push_str(remaining_content);
}
