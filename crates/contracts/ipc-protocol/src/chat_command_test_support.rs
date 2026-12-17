//! A chat command for tests that only need a prompt rendered and tokenized:
//! one user turn of text, thinking off, nothing else set.

use crate::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, RequestId,
};

/// `user_message` as the only turn of a chat with `model`, with no pictures,
/// tools or structured output, thinking off, and every sampling setting but
/// the temperature left to its default.
#[must_use]
pub fn single_user_turn_command(
    request_id: RequestId,
    model: &str,
    user_message: &str,
    max_output_tokens: u16,
    temperature_thousandths: Option<u16>,
) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id,
        model: model.to_owned(),
        messages: vec![ChatMessage::User {
            content: user_message.to_owned(),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            temperature_thousandths,
            thinking_budget: Some(0),
            ..ChatGenerationSettings::with_max_output_tokens(max_output_tokens)
        },
        structured_generation: None,
    }
}

#[cfg(test)]
#[path = "chat_command_test_support_tests.rs"]
mod tests;
