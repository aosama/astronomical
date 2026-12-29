//! Unit tests for System One question parsing and validation.

use super::*;
use crate::test_support::{ordered_json, single_question};

fn parse_error(questions_json_text: &str) -> QuestionDefinitionError {
    parse_system_one_questions(&ordered_json(questions_json_text))
        .expect_err("the questions are invalid")
}

fn repeated_labels_json(label_count: usize) -> String {
    let mut quoted_labels = Vec::with_capacity(label_count);
    for label_index in 0..label_count {
        quoted_labels.push(format!("\"label{label_index}\""));
    }
    format!(
        r#"{{"q": {{"type": "choice", "instructions": "Pick.", "criteria": [{}]}}}}"#,
        quoted_labels.join(",")
    )
}

#[test]
fn should_parse_choice_questions_with_object_descriptions_and_label_lists() {
    let choice_question = single_question(
        r#"{"team": {"type": "choice", "instructions": "Who owns it?",
            "criteria": {"support": "first", "billing": "refunds", "other": "", "support": "bugs"}}}"#,
    );
    assert_eq!(choice_question.name, "team");
    assert_eq!(choice_question.kind(), DecisionQuestionKind::Choice);
    let DecisionQuestionBody::Choice { options } = &choice_question.body else {
        panic!("a choice body");
    };
    assert_eq!(options.len(), 3);
    assert_eq!(options[0].key, "support");
    assert_eq!(
        options[0].description,
        Some(OrderedJsonValue::Text("bugs".to_owned()))
    );
    assert_eq!(
        options[1].description,
        Some(OrderedJsonValue::Text("refunds".to_owned()))
    );
    assert_eq!(options[2].description, None);

    let list_choice = single_question(
        r#"{"mood": {"type": "choice", "instructions": "Pick.", "criteria": ["grave", "merry"]}}"#,
    );
    assert_eq!(list_choice.option_count(), 2);
}

#[test]
fn should_parse_score_and_noul_questions_with_case_insensitive_criteria_and_trimmed_labels() {
    let parsed_questions = parse_system_one_questions(&ordered_json(
        r#"{"urgency": {"type": "score", "criteria": ["low", "high"]},
            "refund": {"type": "noul", "instructions": 42, "weight": 3,
                       "criteria": {"True": "it holds", "FALSE": null},
                       "labels": {"false": " no ", "true": "yes"}}}"#,
    ))
    .expect("valid questions");
    assert_eq!(parsed_questions[0].kind(), DecisionQuestionKind::Score);
    assert_eq!(parsed_questions[0].instructions, None);
    assert_eq!(
        parsed_questions[1].instructions,
        Some(OrderedJsonValue::SignedInteger(42))
    );
    let DecisionQuestionBody::Noul {
        false_description,
        true_description,
        labels,
    } = &parsed_questions[1].body
    else {
        panic!("a noul body");
    };
    assert_eq!(*false_description, None);
    assert_eq!(
        *true_description,
        Some(OrderedJsonValue::Text("it holds".to_owned()))
    );
    assert_eq!(
        *labels,
        Some(NoulLabels {
            false_label: "no".to_owned(),
            true_label: "yes".to_owned(),
        })
    );
}

#[test]
fn should_enforce_maximum_option_and_question_count_boundaries() {
    assert!(
        parse_system_one_questions(&ordered_json(&repeated_labels_json(
            MAXIMUM_OPTIONS_PER_QUESTION,
        )))
        .is_ok()
    );
    assert_eq!(
        parse_error(&repeated_labels_json(MAXIMUM_OPTIONS_PER_QUESTION + 1)),
        QuestionDefinitionError::TooManyOptions {
            question: "q".to_owned(),
            actual: MAXIMUM_OPTIONS_PER_QUESTION + 1,
            maximum: MAXIMUM_OPTIONS_PER_QUESTION,
        }
    );

    let mut question_members = Vec::new();
    for question_index in 0..=MAXIMUM_QUESTIONS_PER_REQUEST {
        question_members.push(format!(r#""q{question_index}": {{"type": "noul"}}"#));
    }
    let at_question_limit = format!(
        "{{{}}}",
        question_members[..MAXIMUM_QUESTIONS_PER_REQUEST].join(",")
    );
    let over_question_limit = format!("{{{}}}", question_members.join(","));
    assert!(parse_system_one_questions(&ordered_json(&at_question_limit)).is_ok());
    assert_eq!(
        parse_error(&over_question_limit),
        QuestionDefinitionError::TooManyQuestions {
            actual: MAXIMUM_QUESTIONS_PER_REQUEST + 1,
            maximum: MAXIMUM_QUESTIONS_PER_REQUEST,
        }
    );
}

#[test]
fn should_reject_malformed_question_maps_names_types_instructions_and_option_order() {
    assert_eq!(
        parse_error("[]"),
        QuestionDefinitionError::QuestionsNotAnObject { actual: "array" }
    );
    assert_eq!(parse_error("{}"), QuestionDefinitionError::NoQuestions);
    assert_eq!(
        parse_error(r#"{"  ": {"type": "noul"}}"#),
        QuestionDefinitionError::BlankQuestionName
    );
    assert_eq!(
        parse_error(r#"{"q": "noul"}"#),
        QuestionDefinitionError::DefinitionNotAnObject {
            question: "q".to_owned(),
            actual: "string",
        }
    );

    for invalid_definition in [
        r#"{"q": {}}"#,
        r#"{"q": {"type": "ranking"}}"#,
        r#"{"q": {"type": 3}}"#,
    ] {
        assert!(matches!(
            parse_error(invalid_definition),
            QuestionDefinitionError::UnknownType { .. }
        ));
    }

    for invalid_instructions in [r#""   ""#, "[]", "{}", "true"] {
        let questions_json_text =
            format!(r#"{{"q": {{"type": "noul", "instructions": {invalid_instructions}}}}}"#);
        assert!(matches!(
            parse_error(&questions_json_text),
            QuestionDefinitionError::InvalidInstructions { .. }
        ));
    }

    assert_eq!(
        parse_error(r#"{"q": {"type": "choice", "criteria": ["a", "b"], "option_order": [1, 0]}}"#),
        QuestionDefinitionError::UnsupportedField {
            question: "q".to_owned(),
            field: "option_order",
        }
    );
}

#[test]
fn should_reject_invalid_criteria_and_labels_across_question_kinds() {
    assert!(matches!(
        parse_error(r#"{"q": {"type": "choice"}}"#),
        QuestionDefinitionError::InvalidCriteria { .. }
    ));
    for (question_kind, invalid_criteria) in [
        ("choice", r#""x""#),
        ("choice", "{}"),
        ("choice", "[]"),
        ("choice", "[1, 2]"),
        ("score", r#"{"low": "x"}"#),
        ("score", "[]"),
        ("score", r#"["low", null]"#),
        ("noul", r#"{"yes": "x"}"#),
        ("noul", r#"["x"]"#),
        ("noul", r#""x""#),
    ] {
        let questions_json_text =
            format!(r#"{{"q": {{"type": "{question_kind}", "criteria": {invalid_criteria}}}}}"#);
        assert!(matches!(
            parse_error(&questions_json_text),
            QuestionDefinitionError::InvalidCriteria { .. }
        ));
    }

    assert_eq!(
        parse_error(r#"{"q": {"type": "choice", "criteria": ["a", "b", "a"]}}"#),
        QuestionDefinitionError::RepeatedChoiceLabel {
            question: "q".to_owned(),
            label: "a".to_owned(),
        }
    );

    for invalid_labels in [
        r#""x""#,
        r#"{"false": "no"}"#,
        r#"{"false": "same", "true": "same"}"#,
        r#"{"false": " ", "true": "yes"}"#,
        r#"{"false": 0, "true": 1}"#,
        r#"{"false": "no", "true": "yes", "maybe": "perhaps"}"#,
    ] {
        let questions_json_text =
            format!(r#"{{"q": {{"type": "noul", "labels": {invalid_labels}}}}}"#);
        assert!(matches!(
            parse_error(&questions_json_text),
            QuestionDefinitionError::InvalidLabels { .. }
        ));
    }
    assert!(matches!(
        parse_error(
            r#"{"q": {"type": "score", "criteria": ["a", "b"], "labels": {"false": "n", "true": "y"}}}"#
        ),
        QuestionDefinitionError::InvalidLabels { .. }
    ));
}
