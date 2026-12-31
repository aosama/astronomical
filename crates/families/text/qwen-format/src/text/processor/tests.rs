use crate::model_generation_processor::MalformedModelOutputDiagnostic;
use crate::model_generation_processor::ModelGenerationOutputError;
use crate::text::output_parser_error::Qwen3_5OutputParserError;
use crate::text::request_output::Qwen3_5RequestOutputError;
use crate::text::tokenizer_error::Qwen3_5TokenizerError;
use crate::vision::image_processor::Qwen3_5ImageProcessingError;
use ipc_protocol::{ChatGenerationFailureReason, ReasoningEffort};

use super::{
    qwen3_5_request_enables_thinking, translate_qwen3_5_preparation_error,
    translate_request_output_error,
};

#[test]
fn should_disable_thinking_for_a_zero_budget_without_removing_model_capability() {
    assert!(!qwen3_5_request_enables_thinking(true, Some(0), None));
    assert!(qwen3_5_request_enables_thinking(true, Some(512), None));
    assert!(qwen3_5_request_enables_thinking(true, None, None));
    assert!(!qwen3_5_request_enables_thinking(false, None, None));
    assert!(!qwen3_5_request_enables_thinking(false, Some(512), None));
}

#[test]
fn should_disable_thinking_when_reasoning_effort_is_off_even_without_a_thinking_budget() {
    assert!(!qwen3_5_request_enables_thinking(
        true,
        None,
        Some(ReasoningEffort::Off)
    ));
    assert!(!qwen3_5_request_enables_thinking(
        false,
        None,
        Some(ReasoningEffort::Off)
    ));
    assert!(!qwen3_5_request_enables_thinking(
        true,
        Some(512),
        Some(ReasoningEffort::Off)
    ));
    for active_effort in [
        ReasoningEffort::Low,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
    ] {
        assert!(qwen3_5_request_enables_thinking(
            true,
            None,
            Some(active_effort)
        ));
        assert!(qwen3_5_request_enables_thinking(
            true,
            Some(512),
            Some(active_effort)
        ));
        assert!(!qwen3_5_request_enables_thinking(
            false,
            None,
            Some(active_effort)
        ));
        assert!(!qwen3_5_request_enables_thinking(
            true,
            Some(0),
            Some(active_effort)
        ));
    }
}

#[test]
fn should_map_a_tokenizer_error_as_fatal_not_malformed() {
    let tokenizer_error = Qwen3_5TokenizerError::GeneratedTokenOutOfVocabulary {
        generated_token_id: 999_999,
        model_vocabulary_size: 248_320,
    };
    let request_output_error = Qwen3_5RequestOutputError::Tokenizer(tokenizer_error);

    let output_error = translate_request_output_error(request_output_error);

    assert!(
        matches!(output_error, ModelGenerationOutputError::Fatal { .. }),
        "a tokenizer error during generation must be Fatal so the worker terminates \
         rather than reporting a reusable malformed-output failure"
    );
}

#[test]
fn should_map_model_context_overflow_to_the_typed_failure() {
    let failure_reason =
        translate_qwen3_5_preparation_error(Qwen3_5TokenizerError::TotalContextTooLarge {
            actual_total_context_tokens: 262_145,
            maximum_total_context_tokens: 262_144,
        });

    assert_eq!(
        failure_reason,
        ChatGenerationFailureReason::ContextLengthExceeded {
            actual_total_context_tokens: 262_145,
            maximum_context_tokens: 262_144,
        }
    );
}

#[test]
fn should_include_the_image_processing_reason_in_an_invalid_request_failure() {
    let image_processing_failure = Qwen3_5ImageProcessingError::AspectRatioTooLarge {
        height_pixels: 1,
        width_pixels: 201,
        aspect_ratio: 201.0,
        maximum_aspect_ratio: 200.0,
    };

    let failure_reason = translate_qwen3_5_preparation_error(
        Qwen3_5TokenizerError::ImageProcessing(image_processing_failure),
    );
    let expected_image_processing_failure_reason = concat!(
        "failed to process chat image input through the vision pipeline: ",
        "image aspect ratio 201.00 exceeds maximum 200.00 for 1x201 image"
    );

    assert_eq!(
        failure_reason,
        ChatGenerationFailureReason::InvalidRequest {
            reason: expected_image_processing_failure_reason.to_owned(),
        }
    );
}

#[test]
fn should_map_a_parser_error_as_malformed_output() {
    let parser_error = Qwen3_5OutputParserError::IncompleteControlMarker;
    let malformed_output_diagnostic = MalformedModelOutputDiagnostic {
        diagnostic_code: "incomplete_control_marker",
        parser_error: "Qwen3.5 output ended in a partial control marker".to_owned(),
        generated_token_ids: vec![101, 202],
        pending_token_ids: vec![202],
        decoded_output_text: "<".to_owned(),
        parser_state: "text",
        parser_pending_output_text: "<".to_owned(),
    };
    let request_output_error = Qwen3_5RequestOutputError::Parser {
        source: parser_error,
        diagnostic: Box::new(malformed_output_diagnostic.clone()),
    };

    let output_error = translate_request_output_error(request_output_error);

    assert_eq!(
        output_error,
        ModelGenerationOutputError::MalformedOutput {
            diagnostic: Box::new(malformed_output_diagnostic),
        }
    );
}

/// A folded-pack processor whose configured window (64 tokens) is far below
/// its pack's own 4,096 positions.
fn folded_pack_processor_with_a_small_configured_window() -> super::Qwen3_5GenerationProcessor {
    super::Qwen3_5GenerationProcessor::from_folded_pack_text_dialect(
        &crate::text::tokenizer::tests::ornith_tokenizer_json_bytes(248_056),
        "synthetic-folded-pack",
        248_320,
        4_096,
        64,
        8_000,
        false,
        false,
    )
    .expect("the synthetic folded-pack processor should load")
}

fn short_chat_command(max_output_tokens: u16) -> ipc_protocol::ChatGenerationCommand {
    // Only the output budget varies; the rest is the plainest chat turn.
    let settings = ipc_protocol::ChatGenerationSettings::with_max_output_tokens(max_output_tokens);
    ipc_protocol::ChatGenerationCommand {
        structured_generation: None,
        tool_choice: ipc_protocol::ChatToolChoice::None,
        tools: Vec::new(),
        settings,
        messages: vec![ipc_protocol::ChatMessage::User {
            images: Vec::new(),
            content: "Romeo, Romeo, wherefore art thou Romeo?".to_owned(),
        }],
        model: "synthetic-folded-pack".to_owned(),
        request_id: ipc_protocol::RequestId::new(8_008),
    }
}

#[test]
fn should_serve_a_folded_pack_request_beyond_the_configured_window_within_the_pack_range() {
    use crate::model_generation_processor::ModelGenerationProcessor;
    let processor = folded_pack_processor_with_a_small_configured_window();
    assert!(
        processor
            .prepare_chat_generation(&short_chat_command(100))
            .is_ok(),
        "the configured window is advisory; the pack's positions are the limit"
    );
}

#[test]
fn should_refuse_a_folded_pack_request_beyond_the_pack_range_as_a_context_overflow() {
    use crate::model_generation_processor::ModelGenerationProcessor;
    let processor = folded_pack_processor_with_a_small_configured_window();
    let Err(failure_reason) = processor.prepare_chat_generation(&short_chat_command(5_000)) else {
        panic!("a request beyond the pack's 4,096 positions must be refused");
    };
    assert!(matches!(
        failure_reason,
        ChatGenerationFailureReason::ContextLengthExceeded {
            maximum_context_tokens: 4_096,
            ..
        }
    ));
}

#[test]
fn should_resolve_unbounded_output_budget_to_remaining_pack_context() {
    use crate::model_generation_processor::ModelGenerationProcessor;
    let processor = folded_pack_processor_with_a_small_configured_window();
    let mut unbounded_command = short_chat_command(100);
    unbounded_command.settings.max_output_tokens = None;

    let prepared = processor
        .prepare_chat_generation(&unbounded_command)
        .expect("an unbounded request should fit within the remaining pack positions");
    let prompt_tokens = prepared.inference_request.input_token_ids().len();
    assert_eq!(
        usize::from(prepared.inference_request.max_output_tokens()),
        4_096 - prompt_tokens,
        "an omitted output cap should dynamically budget remaining artifact context"
    );
}

#[test]
fn should_close_thinking_in_both_request_and_output_parser_when_ipc_reasoning_effort_is_off() {
    use crate::model_generation_processor::ModelGenerationProcessor;
    let processor = super::Qwen3_5GenerationProcessor::from_folded_pack_text_dialect(
        &crate::text::tokenizer::tests::ornith_tokenizer_json_bytes(248_056),
        "synthetic-folded-pack",
        248_320,
        4_096,
        4_096,
        1_024,
        true,
        false,
    )
    .expect("thinking-enabled folded-pack processor should load");
    let mut chat_command = short_chat_command(128);
    chat_command.settings.thinking_budget = None;
    chat_command.settings.reasoning_effort = Some(ReasoningEffort::Off);

    let prepared = processor
        .prepare_chat_generation(&chat_command)
        .expect("ReasoningEffort::Off without a thinking budget should prepare");
    assert!(
        !prepared
            .inference_request
            .generation_starts_inside_thinking_block()
    );
    assert!(!prepared.request_output.enable_thinking());
}

#[test]
fn should_reject_tool_result_images_on_a_text_only_qwen3_5_processor() {
    use crate::model_generation_processor::ModelGenerationProcessor;
    let processor = folded_pack_processor_with_a_small_configured_window();
    let mut chat_command = short_chat_command(32);
    let image = ipc_protocol::ChatImageInput {
        mime_type: "image/jpeg".to_owned(),
        decoded_bytes: vec![0xFF, 0xD8, 0xFF],
    };
    chat_command
        .messages
        .push(ipc_protocol::ChatMessage::tool_result(
            "call_text_only",
            "captured",
            vec![image],
        ));
    let Err(failure_reason) = processor.prepare_chat_generation(&chat_command) else {
        panic!("text-only Qwen3.5 processor must refuse tool-result images");
    };
    assert!(matches!(
        failure_reason,
        ChatGenerationFailureReason::InvalidRequest { .. }
    ));
}
