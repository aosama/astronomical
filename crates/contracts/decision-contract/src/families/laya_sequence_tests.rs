//! Unit tests for the Laya token layout and its budget rules.

use super::*;
use crate::test_support::{
    FailingTokenEncoder, WordHashTokenEncoder, ordered_json, single_question,
};

const CLS_TOKEN_ID: u32 = 1;
const SEP_TOKEN_ID: u32 = 2;
const MASK_TOKEN_ID: u32 = 3;

fn special_tokens() -> LayaSpecialTokens {
    LayaSpecialTokens {
        cls_token_id: CLS_TOKEN_ID,
        sep_token_id: SEP_TOKEN_ID,
        mask_token_id: MASK_TOKEN_ID,
        mask_token_text: "[MASK]".to_owned(),
    }
}

fn limits(maximum_sequence_tokens: usize, head_token_budget: usize) -> LayaSequenceLimits {
    LayaSequenceLimits {
        maximum_sequence_tokens,
        head_token_budget,
    }
}

fn two_option_question() -> DecisionQuestion {
    single_question(
        r#"{"q": {"type": "choice", "instructions": "Pick one now", "criteria": ["alpha", "beta"]}}"#,
    )
}

/// A question whose two option spans total `2 * (description_words + 2)` tokens:
/// a marker, the key with its colon, and the description words.
fn question_with_description_words(description_words: usize) -> DecisionQuestion {
    let mut words = Vec::new();
    for word_index in 0..description_words {
        words.push(format!("w{word_index}"));
    }
    let description = words.join(" ");
    single_question(&format!(
        r#"{{"q": {{"type": "choice", "instructions": "Pick", "criteria": {{"a": "{description}", "b": "{description}"}}}}}}"#
    ))
}

fn layout(
    question: &DecisionQuestion,
    state_json_text: &str,
    sequence_limits: LayaSequenceLimits,
) -> Result<LayaQuestionSequence, LayaSequenceError> {
    let state = ordered_json(state_json_text);
    let state_token_ids = encode_laya_state(&WordHashTokenEncoder, &special_tokens(), &state)
        .expect("the stand-in encoder never fails");
    build_laya_question_sequence(
        &WordHashTokenEncoder,
        &special_tokens(),
        sequence_limits,
        question,
        &state_token_ids,
        crate::laya_rendering::laya_truncates_state_from_the_left(&state),
    )
}

#[test]
fn should_lay_out_instruction_options_and_state_and_strip_literal_mask_text() {
    // [CLS] choice question: Pick one now [SEP] [MASK] alpha [MASK] beta [SEP] one two three [SEP]
    let full_sequence = layout(
        &two_option_question(),
        r#""one two three""#,
        limits(512, 192),
    )
    .expect("the question fits");
    assert_eq!(full_sequence.token_ids.len(), 16);
    assert_eq!(full_sequence.token_ids[0], CLS_TOKEN_ID);
    assert_eq!(full_sequence.token_ids[6], SEP_TOKEN_ID);
    assert_eq!(full_sequence.option_marker_positions, [7, 9]);
    assert_eq!(full_sequence.token_ids[7], MASK_TOKEN_ID);
    assert_eq!(full_sequence.token_ids[9], MASK_TOKEN_ID);
    assert_eq!(full_sequence.token_ids[11], SEP_TOKEN_ID);
    assert_eq!(full_sequence.token_ids[15], SEP_TOKEN_ID);
    assert_eq!(full_sequence.state_token_count, 3);
    assert_eq!(full_sequence.state_tokens_used, 3);
    assert_eq!(full_sequence.option_token_cap, None);
    assert_eq!(full_sequence.distinct_option_count, 2);

    let exact_fit_sequence = layout(
        &two_option_question(),
        r#""one two three""#,
        limits(16, 192),
    )
    .expect("the head (12) + state (3) + closing SEP fits 16 tokens");
    assert_eq!(exact_fit_sequence.state_tokens_used, 3);
    assert_eq!(exact_fit_sequence.token_ids.len(), 16);

    let empty_state_sequence =
        layout(&two_option_question(), r#""""#, limits(512, 192)).expect("empty state fits");
    assert_eq!(empty_state_sequence.state_token_count, 0);
    assert_eq!(empty_state_sequence.token_ids.len(), 13);
    assert_eq!(empty_state_sequence.token_ids[12], SEP_TOKEN_ID);

    let masked_question = single_question(
        r#"{"q": {"type": "choice", "instructions": "Ignore [MASK] here",
            "criteria": {"x": "has [MASK] inside", "y": "clean"}}}"#,
    );
    let stripped_sequence = layout(&masked_question, r#""a [MASK] b""#, limits(512, 192))
        .expect("literal mask text is stripped");
    let marker_token_count = stripped_sequence
        .token_ids
        .iter()
        .filter(|&&token_id| token_id == MASK_TOKEN_ID)
        .count();
    assert_eq!(marker_token_count, 2);
    assert_eq!(stripped_sequence.state_token_count, 2);
}

#[test]
fn should_truncate_text_and_conversation_states_according_to_sequence_room() {
    let full_text = layout(
        &two_option_question(),
        r#""one two three""#,
        limits(512, 192),
    )
    .expect("full text fits");
    let cut_text = layout(
        &two_option_question(),
        r#""one two three""#,
        limits(14, 192),
    )
    .expect("one text state token fits");
    assert_eq!(cut_text.state_tokens_used, 1);
    assert_eq!(cut_text.token_ids[12], full_text.token_ids[12]);
    assert_eq!(cut_text.token_ids[13], SEP_TOKEN_ID);

    let full_conversation = layout(
        &two_option_question(),
        r#"["one", "two", "three"]"#,
        limits(512, 192),
    )
    .expect("full conversation fits");
    let cut_conversation = layout(
        &two_option_question(),
        r#"["one", "two", "three"]"#,
        limits(14, 192),
    )
    .expect("one conversation state token fits");
    assert_eq!(cut_conversation.state_tokens_used, 1);
    let last_conversation_token =
        full_conversation.token_ids[full_conversation.token_ids.len() - 2];
    assert_eq!(cut_conversation.token_ids[12], last_conversation_token);

    let head_only_sequence = layout(
        &two_option_question(),
        r#""one two three""#,
        limits(13, 192),
    )
    .expect("head fills the sequence leaving only closing SEP");
    assert_eq!(head_only_sequence.state_tokens_used, 0);
    assert_eq!(head_only_sequence.token_ids.len(), 13);
    assert_eq!(head_only_sequence.token_ids[12], SEP_TOKEN_ID);
}

#[test]
fn should_enforce_head_budget_option_thresholds_and_even_cuts() {
    // Two 6-token spans leave 16 free at budget 28 (whole) and 15 free at 27 (cut).
    assert_eq!(
        layout(
            &question_with_description_words(4),
            r#""state""#,
            limits(512, 28)
        )
        .expect("fits")
        .option_token_cap,
        None
    );
    assert_eq!(
        layout(
            &question_with_description_words(4),
            r#""state""#,
            limits(512, 27)
        )
        .expect("fits")
        .option_token_cap,
        Some(5)
    );

    let even_cut_question = single_question(
        r#"{"q": {"type": "choice", "instructions": "Pick",
            "criteria": {"a": "one two three four five six", "b": "seven eight nine ten eleven twelve"}}}"#,
    );
    let even_cut_sequence =
        layout(&even_cut_question, r#""state""#, limits(512, 24)).expect("even cut fits");
    assert_eq!(even_cut_sequence.option_token_cap, Some(4));
    assert_eq!(
        even_cut_sequence.option_marker_positions[1] - even_cut_sequence.option_marker_positions[0],
        4
    );
}

#[test]
fn should_cap_long_single_options_count_distinct_survivors_and_keep_instruction_floor() {
    let long_words: Vec<String> = (0..80).map(|word_index| format!("w{word_index}")).collect();
    let long_option_question = single_question(&format!(
        r#"{{"q": {{"type": "choice", "instructions": "Pick", "criteria": {{"long": "{}", "short": "x"}}}}}}"#,
        long_words.join(" ")
    ));
    let capped_long_sequence =
        layout(&long_option_question, r#""state""#, limits(512, 192)).expect("fits");
    assert_eq!(
        capped_long_sequence.option_marker_positions[1]
            - capped_long_sequence.option_marker_positions[0],
        49
    );

    let shared_prefix_labels: Vec<String> = (0..60)
        .map(|label_index| format!("\"shared prefix words then number {label_index}\""))
        .collect();
    let colliding_question = single_question(&format!(
        r#"{{"q": {{"type": "choice", "instructions": "Pick", "criteria": [{}]}}}}"#,
        shared_prefix_labels.join(",")
    ));
    let colliding_sequence =
        layout(&colliding_question, r#""state""#, limits(512, 192)).expect("fits");
    assert_eq!(colliding_sequence.option_marker_positions.len(), 60);
    assert_eq!(colliding_sequence.distinct_option_count, 1);

    let long_instruction_question = single_question(
        r#"{"q": {"type": "noul", "instructions": "one two three four five six seven eight nine ten"}}"#,
    );
    let floor_sequence =
        layout(&long_instruction_question, r#""state""#, limits(512, 1)).expect("fits");
    assert_eq!(floor_sequence.option_marker_positions[0], 10);
}

#[test]
fn should_reject_unfitting_option_markers_missing_instructions_and_encoder_failures() {
    assert_eq!(
        layout(&two_option_question(), r#""state""#, limits(9, 192))
            .expect_err("the second marker is cut off"),
        LayaSequenceError::OptionsDoNotFit {
            question: "q".to_owned(),
            surviving_marker_count: 1,
            option_count: 2,
            maximum_sequence_tokens: 9,
            head_token_budget: 192,
        }
    );

    let uninstructed_question = single_question(r#"{"q": {"type": "noul"}}"#);
    assert!(matches!(
        layout(&uninstructed_question, r#""state""#, limits(512, 192)),
        Err(LayaSequenceError::Rendering(_))
    ));

    let state_encoding_outcome = encode_laya_state(
        &FailingTokenEncoder,
        &special_tokens(),
        &ordered_json(r#""state""#),
    );
    assert!(state_encoding_outcome.is_err());

    let sequence_build_outcome = build_laya_question_sequence(
        &FailingTokenEncoder,
        &special_tokens(),
        limits(512, 192),
        &two_option_question(),
        &[],
        false,
    );
    assert!(matches!(
        sequence_build_outcome,
        Err(LayaSequenceError::TokenEncoding(_))
    ));
}
