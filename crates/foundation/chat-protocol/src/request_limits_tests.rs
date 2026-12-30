use std::fs;

use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationSettings, ChatMessage,
    RequestId, StructuredGenerationConstraint, WorkerEvent, WorkerModelCapabilities,
};
use tempfile::tempdir;

use super::{
    ChatRequestLimits, read_eos_token_ids, ready_chat_worker_event,
    resolve_effective_output_token_budget, validate_context_window,
    validate_unstructured_chat_request_limits,
};
use crate::test_support::word_level_tokenizer;

fn minimal_command(
    max_output_tokens: Option<u16>,
    structured_generation: Option<StructuredGenerationConstraint>,
) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(1),
        model: "test-model".to_owned(),
        messages: vec![ChatMessage::User {
            content: "hello".to_owned(),
            images: Vec::new(),
        }],
        settings: ChatGenerationSettings {
            max_output_tokens,
            temperature_thousandths: None,
            top_p_thousandths: None,
            repetition_penalty_thousandths: None,
            seed: None,
            thinking_budget: None,
            is_thinking_budget_effort_fallback: false,
            preserve_thinking: false,
            reasoning_effort: None,
            pinned_prefix_breakpoints: Vec::new(),
        },
        tools: Vec::new(),
        tool_choice: ipc_protocol::ChatToolChoice::Auto,
        structured_generation,
    }
}

#[test]
fn should_validate_request_limits_and_context_window_boundaries() {
    let limits = ChatRequestLimits {
        context_window: 128,
        max_output_tokens: 32,
    };

    // Positive & exact boundary.
    assert!(
        validate_unstructured_chat_request_limits(
            limits,
            &minimal_command(Some(32), None),
            "model"
        )
        .is_ok()
    );
    assert!(
        validate_unstructured_chat_request_limits(limits, &minimal_command(None, None), "model")
            .is_ok()
    );
    assert!(validate_context_window(limits, 96, 32).is_ok());
    assert_eq!(
        resolve_effective_output_token_budget(limits, 96, Some(32)),
        Ok(32)
    );
    assert_eq!(
        resolve_effective_output_token_budget(limits, 10, None),
        Ok(32)
    );
    assert_eq!(
        resolve_effective_output_token_budget(limits, 127, None),
        Ok(1)
    );

    // Negative: output cap exceeded, structured generation requested, context exceeded.
    assert!(
        validate_unstructured_chat_request_limits(
            limits,
            &minimal_command(Some(33), None),
            "model"
        )
        .is_err()
    );
    assert!(
        validate_unstructured_chat_request_limits(
            limits,
            &minimal_command(Some(16), Some(StructuredGenerationConstraint::JsonObject)),
            "model"
        )
        .is_err()
    );
    assert_eq!(
        validate_context_window(limits, 97, 32),
        Err(ChatGenerationFailureReason::ContextLengthExceeded {
            actual_total_context_tokens: 129,
            maximum_context_tokens: 128,
        })
    );
    assert_eq!(
        resolve_effective_output_token_budget(limits, 128, None),
        Err(ChatGenerationFailureReason::ContextLengthExceeded {
            actual_total_context_tokens: 129,
            maximum_context_tokens: 128,
        })
    );
}

#[test]
fn should_build_ready_event_and_deduplicate_eos_token_ids() {
    let limits = ChatRequestLimits {
        context_window: 8_192,
        max_output_tokens: 2_048,
    };
    let event = ready_chat_worker_event("test-model", limits, true, true, false);
    let WorkerEvent::Ready {
        model_id,
        capabilities:
            WorkerModelCapabilities {
                chat: Some(chat_caps),
                ..
            },
    } = event
    else {
        panic!("expected chat ready event");
    };
    assert_eq!(model_id, "test-model");
    assert_eq!(chat_caps.max_input_tokens, 8_191);
    assert_eq!(chat_caps.max_output_tokens, 2_048);
    assert!(chat_caps.supports_reasoning && chat_caps.supports_tool_calls && !chat_caps.has_vision);

    let model_dir = tempdir().unwrap();
    fs::write(
        model_dir.path().join("generation_config.json"),
        r#"{"eos_token_id": [1, 42, 1]}"#,
    )
    .unwrap();
    let eos_ids = read_eos_token_ids(
        model_dir.path(),
        &word_level_tokenizer(&["<unk>", "<|im_end|>", "<|endoftext|>"]),
        &["<|im_end|>", "<|endoftext|>"],
    );
    assert_eq!(eos_ids, vec![1, 42, 2]);
}
