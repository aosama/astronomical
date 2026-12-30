use super::single_user_turn_command;
use crate::{ChatMessage, ChatToolChoice, RequestId};

#[test]
fn should_carry_the_message_as_the_only_user_turn() {
    let command = single_user_turn_command(RequestId::new(7), "a-model", "hello", 32, Some(700));

    assert_eq!(command.request_id, RequestId::new(7));
    assert_eq!(command.model, "a-model");
    assert_eq!(command.messages.len(), 1);
    assert!(matches!(
        &command.messages[0],
        ChatMessage::User { content, images } if content == "hello" && images.is_empty()
    ));
    assert_eq!(command.settings.max_output_tokens, Some(32));
    assert_eq!(command.settings.temperature_thousandths, Some(700));
}

#[test]
fn should_turn_thinking_off_and_ask_for_no_tools() {
    let command = single_user_turn_command(RequestId::new(0), "a-model", "hello", 1, None);

    assert_eq!(command.settings.thinking_budget, Some(0));
    assert_eq!(command.settings.temperature_thousandths, None);
    assert!(command.tools.is_empty());
    assert!(matches!(command.tool_choice, ChatToolChoice::None));
    assert!(command.structured_generation.is_none());
}

#[test]
fn should_keep_an_empty_message_as_an_empty_turn() {
    let command = single_user_turn_command(RequestId::new(0), "a-model", "", 1, None);

    assert!(matches!(
        &command.messages[0],
        ChatMessage::User { content, .. } if content.is_empty()
    ));
}
