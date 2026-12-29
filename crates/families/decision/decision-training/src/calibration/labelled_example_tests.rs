//! Unit tests for the labelled examples format.

use super::*;
use crate::test_support::ROMEO_AND_JULIET_LINES;

fn example_line(labels_json: &str) -> String {
    format!(
        r#"{{"state": "{}",
            "questions": {{
                "speaker": {{"type": "choice", "instructions": "Who speaks?", "criteria": ["Romeo", "Juliet", "Mercutio"]}},
                "longing": {{"type": "score", "instructions": "How much longing?", "criteria": ["none", "some", "great"]}},
                "romantic": {{"type": "noul", "instructions": "Is this line romantic?"}}
            }},
            "labels": {labels_json}}}"#,
        ROMEO_AND_JULIET_LINES[2]
    )
    .replace('\n', " ")
}

#[test]
fn should_parse_canonical_label_indices_skip_blank_lines_and_count_distinct_states() {
    let positive_line = example_line(r#"{"speaker": "Juliet", "longing": 2, "romantic": true}"#);
    let positive_example = parse_labelled_example(&positive_line, 7).unwrap();
    assert_eq!(positive_example.line_number, 7);
    assert_eq!(
        positive_example.state.as_text(),
        Some(ROMEO_AND_JULIET_LINES[2])
    );
    let positive_indices: Vec<usize> = positive_example
        .labelled_questions
        .iter()
        .map(|question| question.correct_option_index)
        .collect();
    assert_eq!(positive_indices, vec![1, 2, NOUL_TRUE_INDEX]);

    let boundary_line = example_line(r#"{"speaker": "Romeo", "longing": 0, "romantic": false}"#);
    let boundary_example = parse_labelled_example(&boundary_line, 1).unwrap();
    assert_eq!(
        boundary_example.labelled_questions[1].correct_option_index,
        0
    );
    assert_eq!(
        boundary_example.labelled_questions[2].correct_option_index,
        NOUL_FALSE_INDEX
    );

    let examples_text = format!("\n{positive_line}\n   \n{boundary_line}\n");
    let parsed_examples = parse_labelled_examples(&examples_text).unwrap();
    assert_eq!(parsed_examples.len(), 2);
    assert_eq!(parsed_examples[0].line_number, 2);
    assert_eq!(parsed_examples[1].line_number, 4);

    assert_eq!(
        labelled_data_counts(&[]),
        LabelledDataCounts {
            labelled_question_count: 0,
            distinct_state_count: 0,
        }
    );
    assert_eq!(
        labelled_data_counts(&parsed_examples),
        LabelledDataCounts {
            labelled_question_count: 6,
            distinct_state_count: 1,
        }
    );
}

#[test]
fn should_refuse_empty_files_malformed_json_and_mismatched_question_label_sets() {
    assert_eq!(
        parse_labelled_examples("\n  \n"),
        Err(LabelledExampleError::NoExamples)
    );
    assert!(matches!(
        parse_labelled_example("Romeo, Romeo", 3),
        Err(LabelledExampleError::NotJson { line_number: 3, .. })
    ));
    assert_eq!(
        parse_labelled_example("[1, 2]", 4),
        Err(LabelledExampleError::NotAnObject { line_number: 4 })
    );

    let without_labels = format!(
        r#"{{"state": "{}", "questions": {{"romantic": {{"type": "noul", "instructions": "Romantic?"}}}}}}"#,
        ROMEO_AND_JULIET_LINES[4]
    );
    assert_eq!(
        parse_labelled_example(&without_labels, 1),
        Err(LabelledExampleError::MissingMember {
            line_number: 1,
            member_name: "labels",
        })
    );

    let empty_questions = format!(
        r#"{{"state": "{}", "questions": {{}}, "labels": {{}}}}"#,
        ROMEO_AND_JULIET_LINES[5]
    );
    assert!(matches!(
        parse_labelled_example(&empty_questions, 9),
        Err(LabelledExampleError::InvalidQuestions { line_number: 9, .. })
    ));

    let missing_question_label = example_line(r#"{"speaker": "Romeo", "longing": 1}"#);
    assert_eq!(
        parse_labelled_example(&missing_question_label, 1),
        Err(LabelledExampleError::UnlabelledQuestion {
            line_number: 1,
            question: "romantic".to_owned(),
        })
    );

    let unknown_question_label =
        example_line(r#"{"speaker": "Romeo", "longing": 1, "romantic": true, "romantik": true}"#);
    assert_eq!(
        parse_labelled_example(&unknown_question_label, 1),
        Err(LabelledExampleError::LabelForUnknownQuestion {
            line_number: 1,
            question: "romantik".to_owned(),
        })
    );
}

#[test]
fn should_refuse_labels_whose_type_or_option_is_outside_the_question_domain() {
    for unusable_labels in [
        r#"{"speaker": "Tybalt", "longing": 1, "romantic": true}"#,
        r#"{"speaker": 1, "longing": 1, "romantic": true}"#,
        r#"{"speaker": "Romeo", "longing": 3, "romantic": true}"#,
        r#"{"speaker": "Romeo", "longing": -1, "romantic": true}"#,
        r#"{"speaker": "Romeo", "longing": 1.5, "romantic": true}"#,
        r#"{"speaker": "Romeo", "longing": 1, "romantic": "yes"}"#,
    ] {
        let parse_outcome = parse_labelled_example(&example_line(unusable_labels), 1);
        assert!(
            matches!(
                parse_outcome,
                Err(LabelledExampleError::UnusableLabel { .. })
            ),
            "{unusable_labels} was accepted"
        );
    }
}
