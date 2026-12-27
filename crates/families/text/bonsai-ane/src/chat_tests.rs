use chat_protocol::{DeclaredToolSchemas, TagDelimitedReplyReader, expand_image_pad_tokens};
use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationOutput, ChatMessage,
    ChatToolDefinition,
};

use super::convert_messages;

#[test]
fn should_convert_assistant_tool_calls_and_tool_result_messages() {
    let messages = vec![
        ChatMessage::User {
            content: "Draw a lighthouse".to_owned(),
            images: Vec::new(),
        },
        ChatMessage::Assistant {
            content: None,
            reasoning_content: Some("Call generate_image".to_owned()),
            tool_calls: vec![ChatAssistantToolCall {
                id: "call_1".to_owned(),
                function: ChatAssistantToolFunction {
                    name: "generate_image".to_owned(),
                    arguments_json: r#"{"prompt":"lighthouse"}"#.to_owned(),
                },
            }],
        },
        ChatMessage::Tool {
            tool_call_id: "call_1".to_owned(),
            content: r#"{"saved":"lighthouse.png"}"#.to_owned(),
            images: Vec::new(),
        },
    ];
    let converted = convert_messages(&messages, None).unwrap();
    assert!(converted.processed_images.is_empty());
    assert_eq!(converted.image_counts_per_message, vec![0, 0, 0]);
    assert_eq!(converted.template_messages.len(), 3);
    assert_eq!(converted.template_messages[1].role, "assistant");
    assert_eq!(converted.template_messages[1].tool_calls.len(), 1);
    assert_eq!(converted.template_messages[2].role, "tool");
    assert_eq!(
        converted.template_messages[2].content,
        r#"{"saved":"lighthouse.png"}"#
    );
}

#[test]
fn should_stream_reasoning_and_tool_call_through_shared_chat_protocol_reader() {
    let schemas = DeclaredToolSchemas::from_definitions(&[ChatToolDefinition {
        name: "lookup_weather".to_owned(),
        description: None,
        parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.to_owned(),
    }])
    .unwrap();
    let mut reader = TagDelimitedReplyReader::new(true, schemas);
    let mut outputs = reader.push_text_chunk(
        "Plan.</think><tool_call><function=lookup_weather><parameter=city>Cairo</parameter></function></tool_call>",
    );
    outputs.extend(reader.finish_text());
    assert_eq!(
        outputs,
        vec![
            ChatGenerationOutput::Reasoning {
                text: "Plan.".to_owned(),
            },
            ChatGenerationOutput::ToolCall {
                tool_call_index: 0,
                function_name: "lookup_weather".to_owned(),
                arguments_json: r#"{"city":"Cairo"}"#.to_owned(),
            },
        ]
    );
    assert_eq!(
        expand_image_pad_tokens(&[10, 248_056, 20], &[4], Some(248_056)).unwrap(),
        vec![10, 248_056, 248_056, 248_056, 248_056, 20]
    );
}

#[test]
fn should_reject_tool_result_images_when_ane_bundle_has_no_vision_tower() {
    let fake_image = ipc_protocol::ChatImageInput {
        mime_type: "image/png".to_owned(),
        decoded_bytes: vec![1, 2, 3, 4],
    };
    let messages = vec![ChatMessage::tool_result(
        "call_ane",
        "shot",
        vec![fake_image],
    )];
    let error = convert_messages(&messages, None)
        .err()
        .expect("text-only ANE bundle must refuse tool-result images");
    assert!(format!("{error:?}").contains("vision tower"));
}
