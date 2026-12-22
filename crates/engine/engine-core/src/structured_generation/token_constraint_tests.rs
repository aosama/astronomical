use ipc_protocol::StructuredGenerationConstraint;

use super::token_constraint::{StructuredTokenConstraint, normalize_token_piece};

fn compile_regex(pattern: &str, vocabulary_pieces: Vec<String>) -> StructuredTokenConstraint {
    StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::Regex {
            pattern: pattern.to_owned(),
        },
        vocabulary_pieces,
        vec![99],
        Vec::new(),
    )
    .expect("the test regex must compile")
}

#[test]
fn should_mask_choice_tokens_to_juliet_or_romeo() {
    let mut constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::Choice {
            choices: vec!["Juliet".to_owned(), "Romeo".to_owned()],
        },
        vec![
            "Juliet".to_owned(),
            "Romeo".to_owned(),
            "Mercutio".to_owned(),
        ],
        vec![99],
        vec![vec![0], vec![1]],
    )
    .expect("choice compiles");
    let biases = constraint.logit_bias_values();
    assert_eq!(biases[0], 0.0);
    assert_eq!(biases[1], 0.0);
    assert_eq!(biases[2], f32::NEG_INFINITY);
}

#[test]
fn should_complete_choice_after_its_token_sequence() {
    let mut constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::Choice {
            choices: vec!["Juliet".to_owned()],
        },
        vec!["Jul".to_owned(), "iet".to_owned(), "Romeo".to_owned()],
        vec![99],
        vec![vec![0, 1]],
    )
    .expect("choice compiles");
    assert_eq!(constraint.logit_bias_values()[0], 0.0);
    assert_eq!(constraint.logit_bias_values()[1], f32::NEG_INFINITY);
    constraint.accept_visible_token(0);
    assert_eq!(constraint.logit_bias_values()[1], 0.0);
    constraint.accept_visible_token(1);
    assert!(constraint.is_complete());
    assert_eq!(constraint.logit_bias_values()[0], f32::NEG_INFINITY);
    assert_eq!(constraint.logit_bias_values()[1], f32::NEG_INFINITY);
}

#[test]
fn should_allow_json_object_prefixes_and_reject_prose() {
    let vocabulary_pieces = vec!["{".to_owned(), "Two".to_owned(), "}".to_owned()];
    let mut constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::JsonObject,
        vocabulary_pieces,
        vec![99],
        Vec::new(),
    )
    .expect("json compiles");
    let biases = constraint.logit_bias_values();
    assert_eq!(biases[0], 0.0);
    assert_eq!(biases[1], f32::NEG_INFINITY);
    constraint.accept_visible_token(0);
    let biases_after_open = constraint.logit_bias_values();
    assert_eq!(biases_after_open[2], 0.0);
    assert_eq!(biases_after_open[1], f32::NEG_INFINITY);
}

#[test]
fn should_mask_regex_to_one_alternative_per_step() {
    let mut constraint = compile_regex(
        "Romeo|Juliet",
        vec![
            "Romeo".to_owned(),
            "Juliet".to_owned(),
            "Mercutio".to_owned(),
        ],
    );
    let biases = constraint.logit_bias_values();
    assert_eq!(biases[0], 0.0);
    assert_eq!(biases[1], 0.0);
    assert_eq!(biases[2], f32::NEG_INFINITY);
    constraint.accept_visible_token(0);
    assert!(constraint.is_complete());
    let completed_biases = constraint.logit_bias_values();
    assert_eq!(completed_biases[2], f32::NEG_INFINITY);
}

#[test]
fn should_keep_longer_alternatives_reachable() {
    let mut constraint = compile_regex(
        "Romeo|Romeo and Juliet",
        vec!["Romeo".to_owned(), " and".to_owned(), " Juliet".to_owned()],
    );
    let biases = constraint.logit_bias_values();
    assert_eq!(biases[0], 0.0);
    assert_eq!(biases[1], f32::NEG_INFINITY);
    constraint.accept_visible_token(0);
    assert_eq!(constraint.logit_bias_values()[1], 0.0);
    constraint.accept_visible_token(1);
    assert_eq!(constraint.logit_bias_values()[2], 0.0);
    constraint.accept_visible_token(2);
    assert!(constraint.is_complete());
}

#[test]
fn should_fail_open_to_end_of_text_on_a_dead_state() {
    let mut compiled = compile_regex("[0-9]+", vec!["abc".to_owned(), "!".to_owned()]);
    compiled.end_of_sequence_token_ids = vec![1];
    let biases = compiled.logit_bias_values();
    assert_eq!(biases[0], f32::NEG_INFINITY);
    assert_eq!(biases[1], 0.0);
}

#[test]
fn should_normalize_byte_order_marks_of_space_in_regex_pieces() {
    assert_eq!(normalize_token_piece("Ġhello"), " hello");
}

#[test]
fn should_reject_an_unsupported_regex_pattern() {
    let compiled = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::Regex {
            pattern: "([".to_owned(),
        },
        Vec::new(),
        vec![99],
        Vec::new(),
    );
    assert!(
        compiled.is_err(),
        "an unparseable regex must fail request-scoped"
    );
}

#[test]
fn should_force_an_object_brace_piece_as_the_first_json_token() {
    let mut constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::JsonSchema {
            schema_json: r#"{"type":"object"}"#.to_owned(),
        },
        vec![
            "3".to_owned(),
            "true".to_owned(),
            " ".to_owned(),
            "{\"play\"".to_owned(),
        ],
        vec![99],
        Vec::new(),
    )
    .expect("json schema compiles");
    let first_round_biases = constraint.logit_bias_values();
    assert_eq!(first_round_biases[0], f32::NEG_INFINITY);
    assert_eq!(first_round_biases[1], f32::NEG_INFINITY);
    assert_eq!(first_round_biases[2], f32::NEG_INFINITY);
    assert_eq!(first_round_biases[3], 0.0);
}

#[test]
fn should_allow_digits_inside_a_json_object_string_after_the_first_token() {
    let mut constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::JsonObject,
        vec![
            "{".to_owned(),
            "\"".to_owned(),
            "3".to_owned(),
            "Two".to_owned(),
        ],
        vec![99],
        Vec::new(),
    )
    .expect("json object compiles");
    assert_eq!(constraint.logit_bias_values()[2], f32::NEG_INFINITY);
    constraint.accept_visible_token(0);
    let biases_after_open = constraint.logit_bias_values();
    assert_eq!(biases_after_open[1], 0.0);
    constraint.accept_visible_token(1);
    assert_eq!(constraint.logit_bias_values()[2], 0.0);
    assert_eq!(constraint.logit_bias_values()[3], 0.0);
}
