use super::super::tokenizer_request_validation::clamp_model_top_k;
use super::super::validate_context_token_count;
use crate::frozen_config_test_support::*;
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, RequestId,
};

use super::*;

const ORNITH_VOCABULARY_SIZE: u32 = 248_320;
const ORNITH_MAXIMUM_POSITION_COUNT: u32 = 262_144;
const SYNTHETIC_MODEL_ID: &str = "synthetic-qwen3.5";
const ROMEO_AND_JULIET_SOURCE: &str = include_str!(
    "../../../../../../../verification/acceptance/tests/fixtures/model_metrics_5000_romeo_and_juliet_words.txt"
);

pub fn ornith_tokenizer_json_bytes(image_pad_token_id: u32) -> Vec<u8> {
    let vocab = serde_json::json!({
        "<unk>": 0,
        "<|endoftext|>": 248_044,
        "<|im_start|>": 248_045,
        "<|im_end|>": 248_046,
        "<|image_pad|>": image_pad_token_id,
        "<tool_call>": 248_058,
        "</tool_call>": 248_059,
        "<tool_response>": 248_066,
        "</tool_response>": 248_067,
        "<think>": 248_068,
        "</think>": 248_069
    });
    serde_json::to_vec(&serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    }))
    .expect("the synthetic tokenizer JSON should serialize")
}

pub(super) fn ornith_tokenizer_json_bytes_missing_image_pad() -> Vec<u8> {
    let vocab = serde_json::json!({
        "<unk>": 0,
        "<|endoftext|>": 248_044,
        "<|im_start|>": 248_045,
        "<|im_end|>": 248_046,
        "<tool_call>": 248_058,
        "</tool_call>": 248_059,
        "<tool_response>": 248_066,
        "</tool_response>": 248_067,
        "<think>": 248_068,
        "</think>": 248_069,
    });
    serde_json::to_vec(&serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    }))
    .expect("the synthetic tokenizer JSON should serialize")
}

fn synthetic_ornith_tokenizer() -> Qwen3_5Tokenizer {
    Qwen3_5Tokenizer::from_json_bytes(
        &ornith_tokenizer_json_bytes(248_056),
        SYNTHETIC_MODEL_ID,
        ORNITH_VOCABULARY_SIZE,
        ORNITH_MAXIMUM_POSITION_COUNT,
        frozen_ornith_1_0_image_processor(),
    )
    .expect("the synthetic tokenizer should discover every special token ID")
}

fn thinking_budget_probe_command(
    thinking_budget: Option<u16>,
    max_output_tokens: u16,
) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(703),
        model: SYNTHETIC_MODEL_ID.to_owned(),
        messages: Vec::new(),
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            thinking_budget,
            ..ChatGenerationSettings::with_max_output_tokens(max_output_tokens)
        },
        structured_generation: None,
    }
}

#[test]
fn should_discover_special_tokens_digest_mappings_independently_of_formatting_and_reject_missing_tokens()
 {
    let tokenizer = synthetic_ornith_tokenizer();
    assert_eq!(tokenizer.image_pad_token_id(), 248_056);
    assert_eq!(tokenizer.end_of_text_token_id(), 248_044);
    assert_eq!(tokenizer.im_start_token_id(), 248_045);
    assert_eq!(tokenizer.im_end_token_id(), 248_046);
    assert_eq!(tokenizer.think_start_token_id(), 248_068);
    assert_eq!(tokenizer.think_end_token_id(), 248_069);

    let forced_transition_token_ids = tokenizer.forced_thinking_transition_token_ids();
    assert!(forced_transition_token_ids.len() > 1);
    assert_eq!(
        forced_transition_token_ids.last().copied(),
        Some(tokenizer.think_end_token_id())
    );
    assert!(
        tokenizer
            .natural_reasoning_end_token_ids()
            .contains(&tokenizer.tool_call_start_token_id())
    );

    let compact_bytes = ornith_tokenizer_json_bytes(248_056);
    let parsed_document =
        serde_json::from_slice::<serde_json::Value>(&compact_bytes).expect("valid JSON");
    let pretty_bytes = serde_json::to_vec_pretty(&parsed_document).expect("pretty JSON");
    assert_ne!(compact_bytes, pretty_bytes);
    let compact_digest =
        Qwen3_5Tokenizer::token_identifier_mapping_digest(&compact_bytes).expect("compact digest");
    assert_eq!(
        compact_digest,
        Qwen3_5Tokenizer::token_identifier_mapping_digest(&pretty_bytes).expect("pretty digest")
    );
    assert_ne!(
        compact_digest,
        Qwen3_5Tokenizer::token_identifier_mapping_digest(&ornith_tokenizer_json_bytes(248_057))
            .expect("changed digest")
    );

    let missing_token_error = Qwen3_5Tokenizer::from_json_bytes(
        &ornith_tokenizer_json_bytes_missing_image_pad(),
        SYNTHETIC_MODEL_ID,
        ORNITH_VOCABULARY_SIZE,
        ORNITH_MAXIMUM_POSITION_COUNT,
        frozen_ornith_1_0_image_processor(),
    )
    .expect_err("the tokenizer should reject a missing special token");
    assert!(matches!(
        missing_token_error,
        Qwen3_5TokenizerError::DiscoverTokenIds { .. }
    ));
}

#[test]
fn should_validate_context_windows_model_ids_and_top_k_clamping() {
    assert!(validate_context_token_count(40_665, 4_096, 262_144, 262_144).is_ok());
    assert!(validate_context_token_count(150_500, 4_096, 262_144, 150_000).is_ok());
    assert!(validate_context_token_count(258_049, 4_096, 262_144, 262_144).is_err());
    assert!(validate_context_token_count(258_049, 4_096, 262_144, 150_000).is_err());

    assert!(reject_mismatched_model_id(SYNTHETIC_MODEL_ID, SYNTHETIC_MODEL_ID).is_ok());
    assert!(
        reject_mismatched_model_id("astronomical/synthetic-qwen3.5", SYNTHETIC_MODEL_ID).is_ok()
    );
    let model_id_error =
        reject_mismatched_model_id("astronomical/some-other-model", SYNTHETIC_MODEL_ID)
            .expect_err("an unresolvable model ID should be rejected");
    assert!(matches!(
        model_id_error,
        Qwen3_5TokenizerError::ModelIdMismatch { actual_model_id }
            if actual_model_id == "astronomical/some-other-model"
    ));

    for (configured_top_k, expected_top_k) in
        [(7, 7), (65_535, 65_535), (0, 20), (-3, 20), (65_536, 20)]
    {
        assert_eq!(clamp_model_top_k(configured_top_k), expected_top_k);
    }
}

#[test]
fn should_prepare_zero_budget_and_positive_budget_thinking_requests() {
    let tokenizer = synthetic_ornith_tokenizer();
    let zero_budget_command = ChatGenerationCommand {
        request_id: RequestId::new(701),
        model: SYNTHETIC_MODEL_ID.to_owned(),
        messages: vec![ChatMessage::User {
            content: ROMEO_AND_JULIET_SOURCE.to_owned(),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(1_000),
            top_p_thousandths: Some(950),
            thinking_budget: Some(0),
            ..ChatGenerationSettings::with_max_output_tokens(8)
        },
        structured_generation: None,
    };

    let zero_budget_request = tokenizer
        .prepare_chat(&zero_budget_command, false)
        .expect("a thinking-disabled request should prepare");
    assert!(!zero_budget_request.generation_starts_inside_thinking_block());
    assert_eq!(zero_budget_request.thinking_budget(), None);

    let forced_transition_token_ids = vec![50, 51, 52];
    let positive_budget_request =
        text_generation::TextInferenceRequest::new(RequestId::new(702), vec![1, 2, 3], 100)
            .with_thinking_configuration(
                true,
                Some(64),
                forced_transition_token_ids.clone(),
                vec![52, 53],
            );
    assert!(positive_budget_request.generation_starts_inside_thinking_block());
    assert_eq!(positive_budget_request.thinking_budget(), Some(64));
    assert_eq!(
        positive_budget_request.forced_thinking_transition_token_ids(),
        forced_transition_token_ids
    );
}

#[test]
fn should_validate_and_clamp_thinking_allowances_against_output_reservations() {
    for (requested_budget, max_output_tokens, thinking_enabled, expected_budget) in [
        (Some(8), 100, true, Some(8)),
        (Some(8), 12, true, Some(8)),
        (Some(64), 8, true, Some(4)),
        (Some(8), 8, false, None),
    ] {
        let probe_command = thinking_budget_probe_command(requested_budget, max_output_tokens);
        assert_eq!(
            validate_thinking_budget_against_output_reservation(
                &probe_command,
                max_output_tokens,
                thinking_enabled,
                false,
                3,
            )
            .expect("valid reservation"),
            expected_budget
        );
    }

    let under_reserved_command = thinking_budget_probe_command(Some(8), 5);
    let reservation_error = validate_thinking_budget_against_output_reservation(
        &under_reserved_command,
        5,
        true,
        false,
        10,
    )
    .expect_err("an output budget below the transition reservation must be rejected");
    assert!(matches!(
        reservation_error,
        Qwen3_5TokenizerError::ThinkingBudgetOutputReservation {
            max_output_tokens: 5,
            thinking_budget: 0,
            transition_token_count: 10,
        }
    ));
}

#[test]
fn should_skip_effort_fallback_budget_for_native_qwen4_efforts_while_honoring_explicit_budgets() {
    let mut fallback_command = thinking_budget_probe_command(Some(16_384), 32_768);
    fallback_command.settings.is_thinking_budget_effort_fallback = true;
    fallback_command.settings.reasoning_effort = Some(ipc_protocol::ReasoningEffort::Xhigh);

    assert_eq!(
        validate_thinking_budget_against_output_reservation(
            &fallback_command,
            32_768,
            true,
            true,
            3
        )
        .expect("native Qwen4 effort fallback should leave allowance unbounded"),
        None
    );
    assert_eq!(
        validate_thinking_budget_against_output_reservation(
            &fallback_command,
            32_768,
            true,
            false,
            3
        )
        .expect("non-native Qwen3.5 should still enforce the fallback cap"),
        Some(16_384)
    );

    let mut explicit_command = thinking_budget_probe_command(Some(4_096), 32_768);
    explicit_command.settings.is_thinking_budget_effort_fallback = false;
    explicit_command.settings.reasoning_effort = Some(ipc_protocol::ReasoningEffort::High);
    assert_eq!(
        validate_thinking_budget_against_output_reservation(
            &explicit_command,
            32_768,
            true,
            true,
            3
        )
        .expect("explicit numeric budget should still be enforced on Qwen4"),
        Some(4_096)
    );

    // Boundary: a tiny max_output_tokens below the transition reservation still
    // succeeds for a Qwen4 fallback effort (no forced transition applies),
    // whereas an explicit numeric budget rejects with ThinkingBudgetOutputReservation.
    let mut tiny_fallback = thinking_budget_probe_command(Some(2_048), 5);
    tiny_fallback.settings.is_thinking_budget_effort_fallback = true;
    tiny_fallback.settings.reasoning_effort = Some(ipc_protocol::ReasoningEffort::Low);
    assert_eq!(
        validate_thinking_budget_against_output_reservation(&tiny_fallback, 5, true, true, 10)
            .expect("native Qwen4 fallback effort does not reserve transition tokens"),
        None
    );

    let mut tiny_explicit = thinking_budget_probe_command(Some(2_048), 5);
    tiny_explicit.settings.is_thinking_budget_effort_fallback = false;
    assert!(matches!(
        validate_thinking_budget_against_output_reservation(&tiny_explicit, 5, true, true, 10),
        Err(Qwen3_5TokenizerError::ThinkingBudgetOutputReservation { .. })
    ));
}
