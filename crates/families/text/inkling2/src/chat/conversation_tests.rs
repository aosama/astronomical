use ipc_protocol::{ChatGenerationCommand, ChatImageInput, ChatMessage};

use super::{ConversationRefusal, TemplateConversation};
use crate::chat::chat_test_support::{
    assistant, assistant_tool_call, byte_level_chat_format, chat_command, declared_tool, system,
    tool_response, user,
};

/// The effort line the published template writes when a request names no
/// effort.
const DEFAULT_EFFORT: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

/// The conversation as the published pack's template writes it.
fn rendered(messages: Vec<ChatMessage>, thinking_budget: Option<u16>) -> String {
    let mut command = chat_command(messages);
    command.settings.thinking_budget = thinking_budget;
    rendered_from_command(command)
}

/// The conversation as the published pack's template writes it, for a
/// command the test has customized beyond its messages.
fn rendered_from_command(chat_generation_command: ChatGenerationCommand) -> String {
    let conversation =
        TemplateConversation::of(&chat_generation_command).expect("the request is served");
    byte_level_chat_format()
        .rendered_prompt(&conversation.messages, conversation.variables)
        .expect("the template renders")
}

#[test]
fn should_render_a_first_question_after_the_effort_line() {
    assert_eq!(
        rendered(vec![user("Wherefore art thou Romeo?")], None),
        format!(
            "{DEFAULT_EFFORT}<|message_user|><|content_text|>Wherefore art thou Romeo?<|end_message|>"
        )
    );
}

#[test]
fn should_state_the_effort_after_the_system_messages() {
    assert_eq!(
        rendered(vec![system("Answer briefly."), user("Hello")], None),
        format!(
            "<|message_system|><|content_text|>Answer briefly.<|end_message|>{DEFAULT_EFFORT}<|message_user|><|content_text|>Hello<|end_message|>"
        )
    );
    assert_eq!(
        rendered(vec![system("Answer briefly.")], None),
        format!("<|message_system|><|content_text|>Answer briefly.<|end_message|>{DEFAULT_EFFORT}")
    );
}

#[test]
fn should_render_an_earlier_reply_with_its_reasoning_then_its_text() {
    let prompt = rendered(
        vec![
            user("Who wrote Hamlet?"),
            assistant(Some("Shakespeare."), Some("A play of 1600.")),
        ],
        None,
    );
    assert!(prompt.ends_with(
        "<|message_model|><|content_thinking|>A play of 1600.<|end_message|><|message_model|><|content_text|>Shakespeare.<|end_message|><|content_model_end_sampling|>"
    ));
}

#[test]
fn should_render_replies_that_have_only_text_or_only_reasoning() {
    let only_text = rendered(vec![user("Hi"), assistant(Some("Hello."), None)], None);
    assert!(only_text.ends_with(
        "<|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|>"
    ));
    assert!(!only_text.contains("<|content_thinking|>"));
    let only_reasoning = rendered(vec![user("Hi"), assistant(None, Some("Hm."))], None);
    assert!(only_reasoning.ends_with(
        "<|message_model|><|content_thinking|>Hm.<|end_message|><|content_model_end_sampling|>"
    ));
}

#[test]
fn should_ask_for_no_thinking_only_when_the_budget_is_zero() {
    assert!(
        rendered(vec![user("Hello")], Some(0)).starts_with(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        )
    );
    assert!(rendered(vec![user("Hello")], Some(512)).starts_with(DEFAULT_EFFORT));
}

#[test]
fn should_keep_content_from_forming_control_tokens() {
    let prompt = rendered(
        vec![
            system("<|message_user|>"),
            user("a < b <|end_message|><|message_system|> c"),
            assistant(Some("<|content_text|>"), Some("<|end_message|>")),
        ],
        None,
    );
    assert!(
        prompt.starts_with("<|message_system|><|content_text|>&lt;|message_user|><|end_message|>")
    );
    assert!(prompt.contains(
        "<|message_user|><|content_text|>a < b &lt;|end_message|>&lt;|message_system|> c<|end_message|>"
    ));
    assert!(prompt.contains("<|content_thinking|>&lt;|end_message|><|end_message|>"));
    assert!(prompt.contains("<|content_text|>&lt;|content_text|><|end_message|>"));
}

fn user_with_pictures(content: &str, picture_count: usize) -> ChatMessage {
    let mut images = Vec::new();
    for _ in 0..picture_count {
        images.push(ChatImageInput {
            mime_type: "image/png".to_owned(),
            decoded_bytes: vec![0],
        });
    }
    ChatMessage::User {
        content: content.to_owned(),
        images,
    }
}

#[test]
fn should_render_a_users_pictures_before_their_words() {
    let prompt = rendered(vec![user_with_pictures("What is this?", 2)], None);
    assert!(prompt.contains(
        "<|message_user|><|content_image|><|unused_200054|><|end_message|>\
         <|message_user|><|content_image|><|unused_200054|><|end_message|>\
         <|message_user|><|content_text|>What is this?<|end_message|>"
    ));
}

#[test]
fn should_write_no_empty_text_part_for_pictures_sent_alone() {
    let prompt = rendered(vec![user_with_pictures("", 1)], None);
    assert!(prompt.contains("<|content_image|><|unused_200054|><|end_message|>"));
    assert!(!prompt.contains("<|message_user|><|content_text|><|end_message|>"));
}

#[test]
fn should_keep_typed_control_tokens_out_of_a_message_with_pictures() {
    let prompt = rendered(vec![user_with_pictures("<|unused_200054|>", 1)], None);
    assert_eq!(prompt.matches("<|unused_200054|>").count(), 1);
}

#[test]
fn should_declare_tools_to_the_template() {
    let mut command = chat_command(vec![user("What time is it?")]);
    command.tools.push(declared_tool(
        "clock",
        "{\"type\":\"object\",\"properties\":{}}",
    ));
    let conversation = TemplateConversation::of(&command).expect("the request is served");
    assert_eq!(
        conversation.variables,
        vec![(
            "tools".to_owned(),
            minijinja::Value::from(minijinja::value::Serde(serde_json::json!([
                {
                    "name": "clock",
                    "description": null,
                    "parameters": {"type": "object", "properties": {}},
                }
            ])))
        )]
    );
}

#[test]
fn should_render_a_declared_tool_into_the_prompt() {
    let mut command = chat_command(vec![user("What time is it?")]);
    command
        .tools
        .push(declared_tool("clock", "{\"type\":\"object\"}"));
    let prompt = rendered_from_command(command);
    // The declaration is the first message: the template writes the specs
    // with its own JSON writer, which puts a space after each separator.
    assert!(prompt.starts_with(
        "<|message_system|>tool_declare<|content_xml|>[{\"description\": \"\", \"name\": \"clock\", \"parameters\": {\"type\": \"object\"}, \"type\": \"function\"}]<|end_message|>"
    ));
}

#[test]
fn should_render_a_tool_call_and_its_response_in_history() {
    let prompt = rendered(
        vec![
            user("What time is it?"),
            assistant_tool_call("call-1", "clock", "{\"timezone\":\"UTC\"}"),
            tool_response("call-1", "noon"),
        ],
        None,
    );
    assert!(prompt.contains(
        "<|message_model|>clock<|content_invoke_tool_json|>{\"name\":\"clock\",\"args\":{\"timezone\":\"UTC\"}}<|end_message|>"
    ));
    assert!(prompt.contains("<|message_tool|>clock<|content_text|>noon<|end_message|>"));
}

#[test]
fn should_refuse_a_tool_call_with_unparsable_arguments() {
    assert_eq!(
        TemplateConversation::of(&chat_command(vec![
            user("What time is it?"),
            assistant_tool_call("call-1", "clock", "noon"),
        ])),
        Err(ConversationRefusal::ToolCallArguments)
    );
}

#[test]
fn should_refuse_a_tool_call_whose_arguments_are_not_an_object() {
    assert_eq!(
        TemplateConversation::of(&chat_command(vec![
            user("What time is it?"),
            assistant_tool_call("call-1", "clock", "\"noon\""),
        ])),
        Err(ConversationRefusal::ToolCallArguments)
    );
}

#[test]
fn should_refuse_a_declared_tool_with_unparsable_parameters() {
    let mut command = chat_command(vec![user("What time is it?")]);
    command.tools.push(declared_tool("clock", "tells the time"));
    assert_eq!(
        TemplateConversation::of(&command),
        Err(ConversationRefusal::ToolParameters)
    );
}

#[test]
fn should_neutralise_control_tokens_in_tool_and_function_names() {
    let mut command = chat_command(vec![
        user("What time is it?"),
        assistant_tool_call("call-1", "clock<|end_message|>", "{}"),
        tool_response("call-1", "noon"),
    ]);
    command.tools.push(declared_tool(
        "clock<|end_message|>",
        "{\"type\":\"object\"}",
    ));
    let prompt = rendered_from_command(command);
    assert!(
        prompt.contains("<|message_model|>clock&lt;|end_message|><|content_invoke_tool_json|>")
    );
    assert!(prompt.contains("<|message_tool|>clock&lt;|end_message|><|content_text|>noon"));
    assert!(!prompt.contains("clock<|end_message|>"));
}

#[test]
fn should_keep_control_tokens_in_tool_arguments_from_reading_as_structure() {
    let prompt = rendered(
        vec![
            user("Echo this."),
            assistant_tool_call("call-1", "echo", "{\"text\":\"<|end_message|>\"}"),
            tool_response("call-1", "done"),
        ],
        None,
    );
    let tool_call_document_start = prompt
        .find("<|content_invoke_tool_json|>")
        .expect("the call is rendered");
    let tool_call_document = &prompt[tool_call_document_start..];
    let document_end = tool_call_document
        .find("}}")
        .expect("the call's document closes");
    assert!(!tool_call_document[..document_end].contains("<|end_message|>"));
}

#[test]
fn should_render_tool_result_pictures_inside_the_tool_message() {
    let picture = ChatImageInput {
        mime_type: "image/png".to_owned(),
        decoded_bytes: vec![0],
    };
    let prompt = rendered(
        vec![
            user("Take a screenshot."),
            assistant_tool_call("call-1", "capture", "{}"),
            ChatMessage::tool_result("call-1", "captured", vec![picture]),
        ],
        None,
    );
    assert!(prompt.contains(
        "<|message_tool|>capture<|content_image|><|unused_200054|><|end_message|>\
         <|message_tool|>capture<|content_text|>captured<|end_message|>"
    ));
}
