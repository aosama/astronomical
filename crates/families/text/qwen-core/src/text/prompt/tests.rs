use super::Qwen3_5PromptRenderer;
use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatImageInput, ChatMessage,
    ChatToolDefinition,
};

use crate::frozen_config_test_support::frozen_ornith_1_0_image_processor;

#[test]
fn should_render_one_user_turn_with_the_pinned_ornith_thinking_prefix() {
    let rendered_prompt = Qwen3_5PromptRenderer::render(
        &[ChatMessage::User {
            content: "Inspect src.".to_owned(),
            images: Vec::new(),
        }],
        &[],
        true,
        &[],
    )
    .expect("a bounded user-only Ornith conversation should render");

    assert_eq!(
        rendered_prompt,
        "<|im_start|>user\nInspect src.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
}

#[test]
fn should_render_one_user_turn_with_a_closed_thinking_block_when_thinking_is_disabled() {
    let rendered_prompt = Qwen3_5PromptRenderer::render(
        &[ChatMessage::User {
            content: "Inspect src.".to_owned(),
            images: Vec::new(),
        }],
        &[],
        false,
        &[],
    )
    .expect("a bounded user-only Ornith conversation should render");

    assert_eq!(
        rendered_prompt,
        "<|im_start|>user\nInspect src.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn should_render_vision_markers_with_the_correct_image_pad_token_count_per_image() {
    let rendered_prompt = Qwen3_5PromptRenderer::render(
        &[ChatMessage::User {
            content: "Describe this image.".to_owned(),
            images: Vec::new(),
        }],
        &[],
        true,
        &[vec![1560]],
    )
    .expect("a user message with one image should render vision markers");

    assert!(
        rendered_prompt.contains("<|vision_start|>"),
        "rendered prompt must contain vision_start marker"
    );
    assert!(
        rendered_prompt.contains("<|vision_end|>"),
        "rendered prompt must contain vision_end marker"
    );
    let image_pad_count = rendered_prompt.matches("<|image_pad|>").count();
    assert_eq!(
        image_pad_count, 1560,
        "rendered prompt must contain exactly 1560 image_pad tokens for one 1560-token image"
    );
}

#[test]
fn should_not_render_literal_image_pad_text_as_an_image_placeholder() {
    let rendered_prompt = Qwen3_5PromptRenderer::render(
        &[
            ChatMessage::System {
                content: "The literal token <|image_pad|> is documentation, not an image."
                    .to_owned(),
            },
            ChatMessage::User {
                content: "The literal token <|image_pad|> is documentation, not an image."
                    .to_owned(),
                images: Vec::new(),
            },
            ChatMessage::Assistant {
                content: Some(
                    "The literal token <|image_pad|> is documentation, not an image.".to_owned(),
                ),
                reasoning_content: Some(
                    "The literal token <|image_pad|> is documentation, not an image.".to_owned(),
                ),
                tool_calls: vec![ChatAssistantToolCall {
                    id: "call-1".to_owned(),
                    function: ChatAssistantToolFunction {
                        name: "document_token".to_owned(),
                        arguments_json: r#"{"note":"<|image_pad|>"}"#.to_owned(),
                    },
                }],
            },
            ChatMessage::Tool {
                tool_call_id: "call-1".to_owned(),
                content: "The literal token <|image_pad|> is documentation, not an image."
                    .to_owned(),
                images: Vec::new(),
            },
        ],
        &[ChatToolDefinition {
            name: "document_token".to_owned(),
            description: Some(
                "The literal token <|image_pad|> is documentation, not an image.".to_owned(),
            ),
            parameters_json: r#"{"type":"object","description":"<|image_pad|>"}"#.to_owned(),
        }],
        true,
        &[vec![], vec![1], vec![], vec![]],
    )
    .expect("a user message containing literal special-token text should render");

    assert_eq!(
        rendered_prompt.matches("<|image_pad|>").count(),
        1,
        "only renderer-owned image placeholders may appear in the prompt"
    );
}

#[test]
fn should_compute_image_token_counts_from_decoded_image_bytes_and_render_vision_markers() {
    let image_processor = frozen_ornith_1_0_image_processor();
    let processed_image = image_processor
        .process_image_bytes(crate::frozen_config_test_support::SYNTHETIC_RED_PNG_BYTES)
        .expect("synthetic red fixture should preprocess into vision patches");
    let synthetic_image_token_count = processed_image.image_token_count_after_spatial_merge;

    // The synthetic fixture must produce the same token count as the image-processor test.
    assert_eq!(
        synthetic_image_token_count, 64,
        "synthetic red fixture must produce 64 image tokens after spatial merge"
    );

    // Compute image token counts per user message the same way the tokenizer does.
    let messages = vec![ChatMessage::User {
        content: "What do you see in this image?".to_owned(),
        images: vec![ChatImageInput {
            mime_type: "image/png".to_owned(),
            decoded_bytes: crate::frozen_config_test_support::SYNTHETIC_RED_PNG_BYTES.to_vec(),
        }],
    }];
    let image_token_counts_per_message: Vec<Vec<usize>> = messages
        .iter()
        .map(|message| {
            message
                .images()
                .iter()
                .map(|image_input| {
                    image_processor
                        .process_image_bytes(&image_input.decoded_bytes)
                        .expect("decoded image bytes should preprocess")
                        .image_token_count_after_spatial_merge
                })
                .collect()
        })
        .collect();

    let rendered_prompt =
        Qwen3_5PromptRenderer::render(&messages, &[], true, &image_token_counts_per_message)
            .expect("a user message with one image should render with vision markers");

    assert!(
        rendered_prompt.contains("<|vision_start|>"),
        "rendered prompt must contain vision_start marker"
    );
    assert!(
        rendered_prompt.contains("<|vision_end|>"),
        "rendered prompt must contain vision_end marker"
    );
    let image_pad_count = rendered_prompt.matches("<|image_pad|>").count();
    assert_eq!(
        image_pad_count, synthetic_image_token_count,
        "rendered prompt must contain exactly {synthetic_image_token_count} image_pad tokens"
    );
    assert!(
        rendered_prompt.contains("What do you see in this image?"),
        "rendered prompt must contain the user text content"
    );
}

#[test]
fn should_render_model_visible_correction_as_tool_response_then_reopen_assistant_reasoning() {
    let rendered_correction = Qwen3_5PromptRenderer::render_model_visible_correction(
        "The previous tool call requested undeclared function 'open_brain', but no tool with that exact name exists. Please correct the tool call by using one of the exact declared tool names.",
        true,
    );

    assert_eq!(
        rendered_correction,
        "<|im_end|>\n<|im_start|>user\n<tool_response>\nThe previous tool call requested undeclared function 'open_brain', but no tool with that exact name exists. Please correct the tool call by using one of the exact declared tool names.\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
}

#[test]
fn should_render_model_visible_correction_with_closed_thinking_when_thinking_is_disabled() {
    let rendered_correction = Qwen3_5PromptRenderer::render_model_visible_correction(
        "Please correct the tool call.",
        false,
    );

    assert_eq!(
        rendered_correction,
        "<|im_end|>\n<|im_start|>user\n<tool_response>\nPlease correct the tool call.\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn should_render_history_tool_calls_with_malformed_arguments_instead_of_failing() {
    // History is a fidelity path, never a validation gate: the output parser
    // fail-opens malformed model tool calls to the harness, and clients replay
    // that history verbatim. Malformed arguments must render best-effort so
    // the model can observe and correct its own malformed call.
    let rendered_prompt = Qwen3_5PromptRenderer::render(
        &[
            ChatMessage::User {
                content: "Inspect the repository.".to_owned(),
                images: Vec::new(),
            },
            ChatMessage::Assistant {
                content: Some(String::new()),
                reasoning_content: None,
                tool_calls: vec![ChatAssistantToolCall {
                    id: "call-model-invented-1".to_owned(),
                    function: ChatAssistantToolFunction {
                        name: "r=bash".to_owned(),
                        arguments_json: "not json at all".to_owned(),
                    },
                }],
            },
            ChatMessage::Tool {
                tool_call_id: "call-model-invented-1".to_owned(),
                content: "unknown tool".to_owned(),
                images: Vec::new(),
            },
        ],
        &[],
        true,
        &[],
    )
    .expect("malformed history tool-call arguments must never fail the prompt render");

    assert!(
        rendered_prompt.contains("<function=r=bash>"),
        "the model-invented tool-call name must round-trip into the prompt"
    );
    assert!(
        rendered_prompt.contains("not json at all"),
        "malformed arguments must render best-effort instead of being dropped"
    );
}

pub(in crate::text) fn test_user_message(content: &str) -> ChatMessage {
    ChatMessage::User {
        content: content.to_owned(),
        images: Vec::new(),
    }
}

pub(in crate::text) fn test_assistant_tool_calls(
    tool_calls: Vec<ChatAssistantToolCall>,
) -> ChatMessage {
    ChatMessage::Assistant {
        content: None,
        reasoning_content: None,
        tool_calls,
    }
}

pub(in crate::text) fn test_tool_call(
    id: &str,
    name: &str,
    arguments_json: &str,
) -> ChatAssistantToolCall {
    ChatAssistantToolCall {
        id: id.to_owned(),
        function: ChatAssistantToolFunction {
            name: name.to_owned(),
            arguments_json: arguments_json.to_owned(),
        },
    }
}

pub(in crate::text) fn test_tool_result(tool_call_id: &str, content: &str) -> ChatMessage {
    ChatMessage::tool_result(tool_call_id, content, Vec::new())
}

#[test]
fn should_render_tool_result_images_inside_each_tool_response_block() {
    let messages = vec![
        test_user_message("Inspect both tabs."),
        test_assistant_tool_calls(vec![
            test_tool_call("call_1", "inspect", r#"{"tab":"a"}"#),
            test_tool_call("call_2", "inspect", r#"{"tab":"b"}"#),
            test_tool_call("call_3", "inspect", r#"{"tab":"c"}"#),
        ]),
        test_tool_result("call_1", "tab_a text only"),
        test_tool_result("call_2", "tab_b with shot"),
        test_tool_result("call_3", ""),
    ];
    let counts = vec![vec![], vec![], vec![], vec![2], vec![3]];
    let rendered = Qwen3_5PromptRenderer::render(&messages, &[], true, &counts)
        .expect("tool messages carrying images should render inside tool_response blocks");
    let expected_tool_turn = concat!(
        "<|im_start|>user",
        "\n<tool_response>\ntab_a text only\n</tool_response>",
        "\n<tool_response>\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|>tab_b with shot\n</tool_response>",
        "\n<tool_response>\n<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>\n</tool_response>",
        "<|im_end|>\n",
    );
    assert!(
        rendered.contains(expected_tool_turn),
        "expected exact Qwen3.5 tool-response vision placement, got:\n{rendered}"
    );
}

#[test]
fn should_record_qwen3_5_pinned_prefix_byte_breakpoints_for_preamble_and_messages() {
    use ipc_protocol::ChatPinnedPrefixBreakpoint;

    let messages = vec![
        ChatMessage::System {
            content: "System rules.".to_owned(),
        },
        ChatMessage::User {
            content: "First question.".to_owned(),
            images: Vec::new(),
        },
        ChatMessage::Assistant {
            content: Some("First answer.".to_owned()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        },
    ];
    let (rendered, byte_breakpoints) =
        Qwen3_5PromptRenderer::render_with_control_span_and_breakpoints(
            &messages,
            &[],
            false,
            &[],
            &[
                ChatPinnedPrefixBreakpoint::ToolsPreamble,
                ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 1 },
            ],
        )
        .expect("Qwen3.5 prompt with breakpoints should render");

    assert_eq!(byte_breakpoints.len(), 2);
    let preamble = &rendered.as_str()[..byte_breakpoints[0]];
    assert!(preamble.contains("System rules."));
    assert!(preamble.ends_with("<|im_end|>\n"));
    assert!(!preamble.contains("First question."));

    let through_user = &rendered.as_str()[..byte_breakpoints[1]];
    assert!(through_user.contains("First question."));
    assert!(through_user.ends_with("<|im_end|>\n"));
    assert!(!through_user.contains("First answer."));
}
