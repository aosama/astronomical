use ipc_protocol::ChatGenerationOutput;

use super::Inkling2ReplyReader;
use crate::chat::chat_test_support::{
    END_OF_MESSAGE_ID, INVOKE_TOOL_CONTENT_ID, MODEL_MESSAGE_ID, TEXT_CONTENT_ID,
    THINKING_CONTENT_ID, byte_level_chat_format, byte_tokens,
};

/// Feeds a whole reply and joins what each channel received.
fn translated(reply_token_ids: &[u32]) -> (String, String) {
    let mut reasoning = String::new();
    let mut text = String::new();
    for output in translated_outputs(reply_token_ids) {
        match output {
            ChatGenerationOutput::Reasoning { text: delta } => reasoning.push_str(&delta),
            ChatGenerationOutput::Text { text: delta } => text.push_str(&delta),
            ChatGenerationOutput::ToolCall { .. } => panic!("no tool call is expected here"),
        }
    }
    (reasoning, text)
}

/// Feeds a whole reply and returns everything it translated into.
fn translated_outputs(reply_token_ids: &[u32]) -> Vec<ChatGenerationOutput> {
    let chat_format = byte_level_chat_format();
    let mut request_output = Inkling2ReplyReader::default();
    let mut outputs = Vec::new();
    for reply_token_id in reply_token_ids {
        outputs.extend(
            request_output
                .push_token(&chat_format, *reply_token_id)
                .expect("the token translates"),
        );
    }
    outputs.extend(
        request_output
            .finish(&chat_format)
            .expect("the reply finishes"),
    );
    outputs
}

/// The one tool call a reply translates into, when it translates into one.
fn translated_tool_call(reply_token_ids: &[u32]) -> ChatGenerationOutput {
    let tool_call_outputs: Vec<ChatGenerationOutput> = translated_outputs(reply_token_ids)
        .into_iter()
        .filter(|output| matches!(output, ChatGenerationOutput::ToolCall { .. }))
        .collect();
    assert_eq!(
        tool_call_outputs.len(),
        1,
        "the reply translates into exactly one tool call"
    );
    tool_call_outputs.into_iter().next().expect("one tool call")
}

fn message(content_token_id: u32, content: &str) -> Vec<u32> {
    let mut message_token_ids = vec![MODEL_MESSAGE_ID, content_token_id];
    message_token_ids.extend(byte_tokens(content));
    message_token_ids.push(END_OF_MESSAGE_ID);
    message_token_ids
}

/// One tool-call message as the published template writes it: the role
/// token, the function's name, the invoke-tool content token, the JSON
/// document and the end token.
fn tool_call_message(header_name: &str, payload: &str) -> Vec<u32> {
    let mut message_token_ids = vec![MODEL_MESSAGE_ID];
    message_token_ids.extend(byte_tokens(header_name));
    message_token_ids.push(INVOKE_TOOL_CONTENT_ID);
    message_token_ids.extend(byte_tokens(payload));
    message_token_ids.push(END_OF_MESSAGE_ID);
    message_token_ids
}

#[test]
fn should_pass_on_reasoning_and_then_text() {
    let mut reply = message(THINKING_CONTENT_ID, "A sonnet, so praise.");
    reply.extend(message(TEXT_CONTENT_ID, "Thou art more lovely."));
    assert_eq!(
        translated(&reply),
        (
            "A sonnet, so praise.".to_owned(),
            "Thou art more lovely.".to_owned()
        )
    );
}

#[test]
fn should_hold_a_character_until_its_last_byte_arrives() {
    let chat_format = byte_level_chat_format();
    let mut request_output = Inkling2ReplyReader::default();
    for header_token_id in [MODEL_MESSAGE_ID, TEXT_CONTENT_ID] {
        request_output
            .push_token(&chat_format, header_token_id)
            .expect("the header translates");
    }
    let accented_bytes = byte_tokens("é");
    assert_eq!(accented_bytes.len(), 2);
    let after_first_byte = request_output
        .push_token(&chat_format, accented_bytes[0])
        .expect("the first byte translates");
    assert!(after_first_byte.is_empty(), "half a character is not text");
    let after_second_byte = request_output
        .push_token(&chat_format, accented_bytes[1])
        .expect("the second byte translates");
    assert_eq!(
        after_second_byte,
        vec![ChatGenerationOutput::Text {
            text: "é".to_owned()
        }]
    );
}

#[test]
fn should_read_a_tool_call_with_no_arguments() {
    let reply = tool_call_message("", "{\"name\":\"clock\"}");
    assert_eq!(
        translated_tool_call(&reply),
        ChatGenerationOutput::ToolCall {
            tool_call_index: 0,
            function_name: "clock".to_owned(),
            arguments_json: "{}".to_owned(),
        }
    );
}

#[test]
fn should_read_a_tool_call_named_in_its_header() {
    let reply = tool_call_message(
        "weather",
        "{\"name\":\"weather\",\"args\":{\"city\":\"Paris\"}}",
    );
    assert_eq!(
        translated_tool_call(&reply),
        ChatGenerationOutput::ToolCall {
            tool_call_index: 0,
            function_name: "weather".to_owned(),
            arguments_json: "{\"city\":\"Paris\"}".to_owned(),
        }
    );
}

#[test]
fn should_number_a_replys_tool_calls_from_zero_without_gaps() {
    let mut reply = message(TEXT_CONTENT_ID, "Checking.");
    reply.extend(tool_call_message("clock", "{\"name\":\"clock\"}"));
    reply.extend(tool_call_message(
        "weather",
        "{\"name\":\"weather\",\"args\":{}}",
    ));
    let mut tool_call_indexes = Vec::new();
    for output in translated_outputs(&reply) {
        if let ChatGenerationOutput::ToolCall {
            tool_call_index, ..
        } = output
        {
            tool_call_indexes.push(tool_call_index);
        }
    }
    assert_eq!(tool_call_indexes, vec![0, 1]);
}

#[test]
fn should_read_reasoning_a_tool_call_and_text_in_one_reply() {
    let mut reply = message(THINKING_CONTENT_ID, "What time is it?");
    reply.extend(tool_call_message("clock", "{\"name\":\"clock\"}"));
    reply.extend(message(TEXT_CONTENT_ID, "Looking."));
    let mut reasoning = String::new();
    let mut text = String::new();
    let mut tool_call_count = 0;
    for output in translated_outputs(&reply) {
        match output {
            ChatGenerationOutput::Reasoning { text: delta } => reasoning.push_str(&delta),
            ChatGenerationOutput::Text { text: delta } => text.push_str(&delta),
            ChatGenerationOutput::ToolCall { .. } => tool_call_count += 1,
        }
    }
    assert_eq!(reasoning, "What time is it?");
    assert_eq!(text, "Looking.");
    assert_eq!(tool_call_count, 1);
}

#[test]
fn should_prefer_the_header_name_when_the_payload_names_another_function() {
    let reply = tool_call_message("clock", "{\"name\":\"timer\",\"args\":{}}");
    assert_eq!(
        translated_tool_call(&reply),
        ChatGenerationOutput::ToolCall {
            tool_call_index: 0,
            function_name: "clock".to_owned(),
            arguments_json: "{}".to_owned(),
        }
    );
}

#[test]
fn should_drop_a_tool_call_whose_document_does_not_parse() {
    let reply = tool_call_message("clock", "noon, please");
    assert!(translated_outputs(&reply).is_empty());
}

#[test]
fn should_drop_a_tool_call_that_names_no_function() {
    let reply = tool_call_message("", "{\"args\":{\"city\":\"Paris\"}}");
    assert!(translated_outputs(&reply).is_empty());
}

#[test]
fn should_drop_a_tool_call_whose_arguments_are_not_an_object() {
    let reply = tool_call_message("clock", "{\"name\":\"clock\",\"args\":[1]}");
    assert!(translated_outputs(&reply).is_empty());
}

#[test]
fn should_drop_a_tool_call_cut_off_before_its_message_closes() {
    let mut reply = vec![MODEL_MESSAGE_ID];
    reply.extend(byte_tokens("clock"));
    reply.push(INVOKE_TOOL_CONTENT_ID);
    reply.extend(byte_tokens("{\"name\":\"clock\"}"));
    // The end token never arrives; the reply ends inside the tool call.
    assert!(translated_outputs(&reply).is_empty());
}

#[test]
fn should_skip_a_name_between_the_role_and_the_content_token() {
    let mut reply = vec![MODEL_MESSAGE_ID];
    reply.extend(byte_tokens("bard"));
    reply.push(TEXT_CONTENT_ID);
    reply.extend(byte_tokens("Verse."));
    reply.push(END_OF_MESSAGE_ID);
    assert_eq!(translated(&reply), (String::new(), "Verse.".to_owned()));
}

#[test]
fn should_keep_content_the_model_wrote_without_a_header() {
    assert_eq!(
        translated(&byte_tokens("Plain.")),
        (String::new(), "Plain.".to_owned())
    );
}

#[test]
fn should_emit_what_is_held_when_the_reply_ends_inside_a_character() {
    let mut reply = vec![MODEL_MESSAGE_ID, TEXT_CONTENT_ID];
    reply.extend(byte_tokens("caf"));
    reply.push(byte_tokens("é")[0]);
    let (_, text) = translated(&reply);
    assert!(text.starts_with("caf"));
    assert!(text.ends_with(char::REPLACEMENT_CHARACTER));
}

#[test]
fn should_fail_on_a_token_outside_the_vocabulary() {
    let chat_format = byte_level_chat_format();
    let mut request_output = Inkling2ReplyReader::default();
    let outside_vocabulary = 9_999;
    let translation = request_output.push_token(&chat_format, outside_vocabulary);
    let finished = request_output.finish(&chat_format);
    // The tokenizer either refuses the id or decodes it to nothing; it must
    // never invent text for it.
    let invented_text =
        translation.into_iter().chain(finished).flatten().any(
            |output| matches!(output, ChatGenerationOutput::Text { text } if !text.is_empty()),
        );
    assert!(!invented_text);
}

#[test]
fn should_read_a_tool_call_whose_document_holds_a_stray_control_token() {
    let mut reply = vec![MODEL_MESSAGE_ID];
    reply.extend(byte_tokens("weather"));
    reply.push(INVOKE_TOOL_CONTENT_ID);
    reply.extend(byte_tokens("{\"name\":\"weather\","));
    reply.push(TEXT_CONTENT_ID);
    reply.extend(byte_tokens("\"args\":{\"city\":\"Verona\"}}"));
    reply.push(END_OF_MESSAGE_ID);
    assert_eq!(
        translated_outputs(&reply),
        vec![ChatGenerationOutput::ToolCall {
            tool_call_index: 0,
            function_name: "weather".to_owned(),
            arguments_json: "{\"city\":\"Verona\"}".to_owned(),
        }]
    );
}
