use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationOutput, ChatMessage,
    ChatToolDefinition,
};
use serde_json::json;

use super::{convert_messages, expand_image_pad_tokens};
use crate::reply_reader::BonsaiAneReplyReader;
use crate::tool_calls::DeclaredToolSchemas;
use text_generation::{ImageGrid, ProcessedImage};

fn declared_image_tool() -> DeclaredToolSchemas {
    DeclaredToolSchemas::from_definitions(&[ChatToolDefinition {
        name: "generate_image".to_owned(),
        description: Some("Create an image".to_owned()),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "seed": {"type": "integer"}
            }
        })
        .to_string(),
    }])
    .unwrap()
}

#[test]
fn should_split_reasoning_and_visible_text_across_partial_tags() {
    let mut reader = BonsaiAneReplyReader::default();
    let chunks = ["<thi", "nk>plan ", "step 1</th", "ink>Final answer"];
    let mut outputs = Vec::new();
    for chunk in chunks {
        reader.pending_tag_buffer.push_str(chunk);
        outputs.extend(reader.drain_complete_outputs(false));
    }
    outputs.extend(reader.finish());

    let mut reasoning = String::new();
    let mut visible = String::new();
    for output in outputs {
        match output {
            ChatGenerationOutput::Reasoning { text } => reasoning.push_str(&text),
            ChatGenerationOutput::Text { text } => visible.push_str(&text),
            ChatGenerationOutput::ToolCall { .. } => panic!("unexpected tool call"),
        }
    }
    assert_eq!(reasoning, "plan step 1");
    assert_eq!(visible, "Final answer");
}

#[test]
fn should_stream_reasoning_prefix_then_tool_call_across_chunk_boundaries() {
    let mut reader = BonsaiAneReplyReader::new(true, declared_image_tool());
    let chunks = [
        "I should draw a cat.</th",
        "ink>\n<tool_",
        "call>\n<function=generate_image>\n<parameter=prompt>\n",
        "a fluffy cat\n</parameter>\n<parameter=seed>\n42\n</parameter>\n",
        "</function>\n</tool_",
        "call>",
    ];
    let mut outputs = Vec::new();
    for chunk in chunks {
        reader.pending_tag_buffer.push_str(chunk);
        outputs.extend(reader.drain_complete_outputs(false));
    }
    outputs.extend(reader.finish());

    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for output in outputs {
        match output {
            ChatGenerationOutput::Reasoning { text } => reasoning.push_str(&text),
            ChatGenerationOutput::ToolCall {
                tool_call_index,
                function_name,
                arguments_json,
            } => tool_calls.push((tool_call_index, function_name, arguments_json)),
            ChatGenerationOutput::Text { text } => assert!(text.trim().is_empty()),
        }
    }
    assert_eq!(reasoning, "I should draw a cat.");
    assert_eq!(
        tool_calls,
        vec![(
            0,
            "generate_image".to_owned(),
            r#"{"prompt":"a fluffy cat","seed":42}"#.to_owned()
        )]
    );
}

#[test]
fn should_fail_open_on_malformed_tool_call_and_flush_unclosed_reasoning() {
    let mut empty_reader = BonsaiAneReplyReader::default();
    assert!(empty_reader.finish().is_empty());

    let mut unclosed_reader = BonsaiAneReplyReader::default();
    unclosed_reader
        .pending_tag_buffer
        .push_str("<think>partial thought");
    let mut flushed = unclosed_reader.drain_complete_outputs(false);
    flushed.extend(unclosed_reader.finish());
    assert_eq!(
        flushed,
        vec![ChatGenerationOutput::Reasoning {
            text: "partial thought".to_owned(),
        }]
    );

    let mut malformed_reader = BonsaiAneReplyReader::new(false, declared_image_tool());
    malformed_reader
        .pending_tag_buffer
        .push_str("<tool_call>not valid xml</tool_call>");
    let malformed_outputs = malformed_reader.finish();
    assert_eq!(
        malformed_outputs,
        vec![ChatGenerationOutput::Text {
            text: "not valid xml".to_owned(),
        }]
    );
}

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
        },
    ];
    let (converted, images) = convert_messages(&messages, None).unwrap();
    assert!(images.is_empty());
    assert_eq!(converted.len(), 3);
    assert_eq!(converted[1].role, "assistant");
    assert_eq!(converted[1].tool_calls.len(), 1);
    assert_eq!(converted[2].role, "tool");
    assert_eq!(converted[2].content, r#"{"saved":"lighthouse.png"}"#);
}

#[test]
fn should_expand_image_pad_tokens_for_processed_images() {
    let fake_image = ProcessedImage {
        encoded_image_sha256: [0_u8; 32],
        pixel_values: Vec::new(),
        pixel_values_row_count: 16,
        pixel_values_column_count: 1536,
        image_grid: ImageGrid {
            temporal_patch_count: 1,
            height_patch_count: 4,
            width_patch_count: 4,
        },
        resized_height_pixels: 64,
        resized_width_pixels: 64,
        image_token_count_after_spatial_merge: 4,
    };
    let expanded =
        expand_image_pad_tokens(&[10, 248_056, 20], &[fake_image], Some(248_056)).unwrap();
    assert_eq!(expanded, vec![10, 248_056, 248_056, 248_056, 248_056, 20]);
}
