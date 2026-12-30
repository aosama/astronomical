use engine_core::model_generation_processor::ModelGenerationProcessor;
use ipc_protocol::{
    ChatGenerationFailureReason, ChatGenerationOutput, WorkerEvent, WorkerModelCapabilities,
};

use super::{Inkling2GenerationProcessor, Inkling2RequestLimits};
use crate::chat::chat_test_support::{
    END_OF_MESSAGE_ID, END_OF_SAMPLING_ID, END_OF_TEXT_ID, IMAGE_PLACEHOLDER_ID,
    INVOKE_TOOL_CONTENT_ID, MODEL_MESSAGE_ID, TEXT_CONTENT_ID, USER_MESSAGE_ID,
    assistant_tool_call, byte_level_chat_format, byte_tokens, chat_command, declared_tool,
    tool_response, user,
};
use crate::vision::PictureTiling;

fn processor(context_window: u32) -> Inkling2GenerationProcessor {
    Inkling2GenerationProcessor::with_chat_format(
        byte_level_chat_format(),
        "publisher/pack",
        Inkling2RequestLimits {
            context_window,
            max_output_tokens: 128,
        },
        false,
    )
}

#[test]
fn should_prepare_the_rendered_prompt_as_tokens() {
    let prepared = processor(4_096)
        .prepare_chat_generation(&chat_command(vec![user("Hi")]))
        .expect("the request prepares");
    let inference_request = prepared.inference_request;
    let prompt_token_ids = inference_request.input_token_ids();
    let mut expected_tail = vec![USER_MESSAGE_ID, TEXT_CONTENT_ID];
    expected_tail.extend(byte_tokens("Hi"));
    expected_tail.push(END_OF_MESSAGE_ID);
    assert!(prompt_token_ids.ends_with(&expected_tail));
    assert_eq!(inference_request.max_output_tokens(), 64);
    assert_eq!(inference_request.thinking_budget(), None);
    assert!(!inference_request.generation_starts_inside_thinking_block());
}

#[test]
fn should_refuse_a_prompt_that_does_not_fit_the_context_with_its_reply() {
    // The effort message and the question are well over 32 tokens, and the
    // reply may take 64 more.
    let refusal = processor(96)
        .prepare_chat_generation(&chat_command(vec![user("Shall I compare thee?")]))
        .err()
        .map(|failure| {
            matches!(
                failure,
                ChatGenerationFailureReason::ContextLengthExceeded {
                    maximum_context_tokens: 96,
                    ..
                }
            )
        });
    assert_eq!(refusal, Some(true));
}

#[test]
fn should_accept_a_prompt_that_exactly_fills_the_context() {
    let exact_processor = processor(4_096);
    let prepared = exact_processor
        .prepare_chat_generation(&chat_command(vec![user("Hi")]))
        .expect("the request prepares");
    let prompt_token_count = prepared.inference_request.input_token_ids().len() as u32;
    let filled_context = prompt_token_count + 64;
    assert!(
        processor(filled_context)
            .prepare_chat_generation(&chat_command(vec![user("Hi")]))
            .is_ok()
    );
    assert!(
        processor(filled_context - 1)
            .prepare_chat_generation(&chat_command(vec![user("Hi")]))
            .is_err()
    );
}

#[test]
fn should_refuse_an_output_limit_above_the_models() {
    let mut command = chat_command(vec![user("Hi")]);
    command.settings.max_output_tokens = Some(129);
    assert!(processor(4_096).prepare_chat_generation(&command).is_err());
}

#[test]
fn should_resolve_an_unbounded_output_budget_from_remaining_context() {
    let mut command = chat_command(vec![user("Hi")]);
    command.settings.max_output_tokens = None;

    let prepared = processor(4_096)
        .prepare_chat_generation(&command)
        .expect("an unbounded request should fit within the model capability ceiling");
    assert_eq!(prepared.inference_request.max_output_tokens(), 128);

    let prompt_tokens = prepared.inference_request.input_token_ids().len() as u32;
    let tight_prepared = processor(prompt_tokens + 1)
        .prepare_chat_generation(&command)
        .expect("an unbounded request with one token of room should still be admitted");
    assert_eq!(tight_prepared.inference_request.max_output_tokens(), 1);

    assert!(matches!(
        processor(prompt_tokens).prepare_chat_generation(&command),
        Err(ChatGenerationFailureReason::ContextLengthExceeded { .. })
    ));
}

#[test]
fn should_end_a_reply_on_either_end_token_and_on_nothing_else() {
    let processor = processor(4_096);
    assert!(processor.is_end_of_sequence_token(END_OF_SAMPLING_ID));
    assert!(processor.is_end_of_sequence_token(END_OF_TEXT_ID));
    assert!(!processor.is_end_of_sequence_token(END_OF_MESSAGE_ID));
    assert!(!processor.is_end_of_sequence_token(u32::from(b'a')));
    assert_eq!(processor.end_of_message_token_id(), END_OF_MESSAGE_ID);
}

#[test]
fn should_translate_reply_tokens_into_text() {
    let processor = processor(4_096);
    let prepared = processor
        .prepare_chat_generation(&chat_command(vec![user("Hi")]))
        .expect("the request prepares");
    let mut request_output = prepared.request_output;
    let mut reply = vec![MODEL_MESSAGE_ID, TEXT_CONTENT_ID];
    reply.extend(byte_tokens("Hello"));
    let mut text = String::new();
    for reply_token_id in reply {
        let (outputs, model_feedback_token_ids) = processor
            .translate_generated_token(&mut request_output, reply_token_id)
            .expect("the token translates")
            .into_parts();
        assert!(model_feedback_token_ids.is_empty());
        for output in outputs {
            if let ChatGenerationOutput::Text { text: delta } = output {
                text.push_str(&delta);
            }
        }
    }
    assert_eq!(text, "Hello");
    assert!(
        processor
            .finish_request_output(&mut request_output)
            .expect("the reply finishes")
            .is_empty()
    );
}

#[test]
fn should_advertise_reasoning_and_tool_calls_without_a_tower() {
    let WorkerEvent::Ready {
        model_id,
        capabilities:
            WorkerModelCapabilities {
                chat: Some(chat_capabilities),
                ..
            },
    } = processor(4_096).ready_event()
    else {
        panic!("a loaded chat model announces that it is ready");
    };
    assert_eq!(model_id, "publisher/pack");
    assert!(chat_capabilities.supports_reasoning);
    assert!(chat_capabilities.supports_tool_calls);
    assert!(!chat_capabilities.has_vision);
}

#[test]
fn should_prepare_a_request_with_tools_and_a_tool_response() {
    let mut command = chat_command(vec![
        user("What time is it?"),
        assistant_tool_call("call-1", "clock", "{\"timezone\":\"UTC\"}"),
        tool_response("call-1", "noon"),
    ]);
    command
        .tools
        .push(declared_tool("clock", "{\"type\":\"object\"}"));
    let prepared = processor(4_096)
        .prepare_chat_generation(&command)
        .expect("the request is served");
    // The prompt declares the tools, names the call and answers it: the
    // invoke-tool token is in the prompt once for the call in history.
    let invoke_tool_tokens = prepared
        .inference_request
        .input_token_ids()
        .iter()
        .filter(|token_id| **token_id == INVOKE_TOOL_CONTENT_ID)
        .count();
    assert_eq!(invoke_tool_tokens, 1);
}

#[test]
fn should_translate_a_tool_call_reply() {
    let processor = processor(4_096);
    let prepared = processor
        .prepare_chat_generation(&chat_command(vec![user("What time is it?")]))
        .expect("the request prepares");
    let mut request_output = prepared.request_output;
    let mut reply = vec![MODEL_MESSAGE_ID];
    reply.extend(byte_tokens("clock"));
    reply.push(INVOKE_TOOL_CONTENT_ID);
    reply.extend(byte_tokens("{\"name\":\"clock\",\"args\":{}}"));
    reply.push(END_OF_MESSAGE_ID);
    let mut tool_calls = Vec::new();
    for reply_token_id in reply {
        let (outputs, _) = processor
            .translate_generated_token(&mut request_output, reply_token_id)
            .expect("the token translates")
            .into_parts();
        tool_calls.extend(outputs);
    }
    assert_eq!(
        tool_calls,
        vec![ChatGenerationOutput::ToolCall {
            tool_call_index: 0,
            function_name: "clock".to_owned(),
            arguments_json: "{}".to_owned(),
        }]
    );
}

/// The processor of a pack whose tower reads 2-pixel sub-patches, two per
/// side of a 4-pixel region.
fn picture_processor() -> Inkling2GenerationProcessor {
    processor(4_096)
        .with_pictures(
            PictureTiling {
                patch_edge_pixels: 2,
                merge_size: 2,
            },
            None,
        )
        .expect("the fixture tokenizer has the image placeholder")
}

fn user_with_a_picture(width_pixels: u32, height_pixels: u32) -> ipc_protocol::ChatMessage {
    let mut encoded_picture = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::new(width_pixels, height_pixels))
        .write_to(
            &mut std::io::Cursor::new(&mut encoded_picture),
            image::ImageFormat::Png,
        )
        .expect("the test picture encodes");
    ipc_protocol::ChatMessage::User {
        content: "What is in this picture?".to_owned(),
        images: vec![ipc_protocol::ChatImageInput {
            mime_type: "image/png".to_owned(),
            decoded_bytes: encoded_picture,
        }],
    }
}

#[test]
fn should_write_one_image_token_per_region_of_a_picture() {
    // 10 by 6 pixels in 4-pixel regions: 3 by 2 regions.
    let prepared = picture_processor()
        .prepare_chat_generation(&chat_command(vec![user_with_a_picture(10, 6)]))
        .expect("the picture question prepares");
    let request = prepared.inference_request;
    let image_tokens = request
        .input_token_ids()
        .iter()
        .filter(|token_id| **token_id == IMAGE_PLACEHOLDER_ID)
        .count();
    assert_eq!(image_tokens, 6);
    #[cfg(feature = "direct-mlx")]
    assert_eq!(request.image_pad_token_id(), Some(IMAGE_PLACEHOLDER_ID));
    assert_eq!(request.processed_visual_images().len(), 1);
    assert_eq!(
        request.processed_visual_images()[0].pixel_values_row_count,
        6 * 4
    );
}

#[test]
fn should_refuse_a_picture_on_a_pack_without_a_tower() {
    let refusal = processor(4_096)
        .prepare_chat_generation(&chat_command(vec![user_with_a_picture(4, 4)]))
        .err();
    assert!(matches!(
        refusal,
        Some(ChatGenerationFailureReason::InvalidRequest { reason })
            if reason.contains("does not accept images")
    ));
}

#[test]
fn should_count_a_pictures_tokens_against_the_context() {
    // 40 by 40 pixels is 100 regions, so 100 image tokens.
    let refusal = picture_processor()
        .prepare_chat_generation(&chat_command(vec![user_with_a_picture(40, 40)]))
        .err();
    assert!(refusal.is_none(), "a large context holds the picture");
    let small_context_processor = processor(120)
        .with_pictures(
            PictureTiling {
                patch_edge_pixels: 2,
                merge_size: 2,
            },
            None,
        )
        .expect("the placeholder is found");
    assert!(matches!(
        small_context_processor
            .prepare_chat_generation(&chat_command(vec![user_with_a_picture(40, 40)])),
        Err(ChatGenerationFailureReason::ContextLengthExceeded { .. })
    ));
}

#[test]
fn should_advertise_vision_only_for_a_pack_with_a_tower() {
    for (processor, has_vision) in [(processor(4_096), false), (picture_processor(), true)] {
        let WorkerEvent::Ready {
            capabilities:
                WorkerModelCapabilities {
                    chat: Some(chat_capabilities),
                    ..
                },
            ..
        } = processor.ready_event()
        else {
            panic!("a loaded chat model announces that it is ready");
        };
        assert_eq!(chat_capabilities.has_vision, has_vision);
    }
}

#[test]
fn should_refuse_a_pack_naming_another_image_token_than_its_tokenizer() {
    let refusal = processor(4_096)
        .with_pictures(
            PictureTiling {
                patch_edge_pixels: 2,
                merge_size: 2,
            },
            Some(200_054),
        )
        .err();
    assert!(matches!(
        refusal,
        Some(crate::chat::Inkling2ChatFormatError::ImageTokenMismatch {
            stated: 200_054,
            found: IMAGE_PLACEHOLDER_ID
        })
    ));
}
