//! Unit contracts for reading a `decide` invocation's state and questions:
//! every source they can come from, and every way the input can be wrong.

use std::path::PathBuf;

use decision_contract::OrderedJsonValue;

use super::{ASK_QUESTION_NAME, resolve_questions, resolve_state};
use crate::verbs::decide::{DecideArguments, DecideError, DecideQuestionsSource};

fn decide_arguments(state_text: Option<&str>, state_is_json: bool) -> DecideArguments {
    DecideArguments {
        state_text: state_text.map(str::to_owned),
        state_file_path: None,
        state_is_json,
        questions_source: DecideQuestionsSource::Ask("Is a refund requested?".to_owned()),
        model_id: None,
    }
}

#[test]
fn should_resolve_asked_inline_and_file_questions_preserving_member_order() {
    let asked_questions = resolve_questions(&DecideQuestionsSource::Ask(
        "Is a refund requested?".to_owned(),
    ))
    .expect("an asked question should resolve");
    let asked_definition = asked_questions
        .member(ASK_QUESTION_NAME)
        .expect("the asked question should be named");
    assert_eq!(
        asked_definition
            .member("type")
            .and_then(OrderedJsonValue::as_text),
        Some("noul")
    );
    assert_eq!(
        asked_definition
            .member("instructions")
            .and_then(OrderedJsonValue::as_text),
        Some("Is a refund requested?")
    );

    let inline_questions = resolve_questions(&DecideQuestionsSource::InlineJson(
        r#"{"zeta": {"type": "noul"}, "alpha": {"type": "noul"}}"#.to_owned(),
    ))
    .expect("inline questions should parse");
    let question_names: Vec<&str> = inline_questions
        .as_object()
        .expect("the questions should be an object")
        .iter()
        .map(|question_member| question_member.key.as_str())
        .collect();
    assert_eq!(question_names, ["zeta", "alpha"]);

    let scratch_directory = tempfile::tempdir().expect("scratch directory should be created");
    let questions_file_path = scratch_directory.path().join("questions.json");
    std::fs::write(
        &questions_file_path,
        r#"{"urgent": {"type": "noul", "instructions": "Is it urgent?"}}"#,
    )
    .expect("the questions file should be writable");
    let file_questions = resolve_questions(&DecideQuestionsSource::File(questions_file_path))
        .expect("a questions file should resolve");
    assert!(file_questions.member("urgent").is_some());
}

#[test]
fn should_resolve_plain_json_stdin_and_file_states() {
    let mut empty_stdin = std::io::empty();
    assert_eq!(
        resolve_state(
            &decide_arguments(Some(r#"{"a": 1}"#), false),
            &mut empty_stdin
        )
        .expect("a text state should resolve"),
        OrderedJsonValue::Text(r#"{"a": 1}"#.to_owned())
    );

    let json_state = resolve_state(
        &decide_arguments(Some(r#"{"a": 1}"#), true),
        &mut empty_stdin,
    )
    .expect("a JSON state should resolve");
    assert_eq!(
        json_state.member("a"),
        Some(&OrderedJsonValue::SignedInteger(1))
    );

    let mut cursor_stdin = std::io::Cursor::new(b"We were billed twice.".to_vec());
    assert_eq!(
        resolve_state(&decide_arguments(None, false), &mut cursor_stdin)
            .expect("a stdin state should resolve"),
        OrderedJsonValue::Text("We were billed twice.".to_owned())
    );

    let scratch_directory = tempfile::tempdir().expect("scratch directory should be created");
    let state_file_path = scratch_directory.path().join("state.txt");
    std::fs::write(&state_file_path, "Once more unto the breach, dear friends.")
        .expect("the state file should be writable");
    let mut untouched_stdin = std::io::Cursor::new(b"standard input must not be read".to_vec());
    let mut file_arguments = decide_arguments(None, false);
    file_arguments.state_file_path = Some(state_file_path);
    assert_eq!(
        resolve_state(&file_arguments, &mut untouched_stdin).expect("a state file should resolve"),
        OrderedJsonValue::Text("Once more unto the breach, dear friends.".to_owned())
    );
}

#[test]
fn should_reject_empty_malformed_or_unreadable_questions_and_states() {
    assert!(matches!(
        resolve_questions(&DecideQuestionsSource::Ask("  \n".to_owned())),
        Err(DecideError::EmptyQuestion)
    ));
    assert!(matches!(
        resolve_questions(&DecideQuestionsSource::InlineJson("{not json".to_owned())),
        Err(DecideError::QuestionsNotJson { .. })
    ));

    let missing_questions_path = PathBuf::from("this-questions-file-does-not-exist.json");
    assert!(matches!(
        resolve_questions(&DecideQuestionsSource::File(missing_questions_path.clone())),
        Err(DecideError::InputFileUnreadable { file_path, .. })
            if file_path == missing_questions_path
    ));

    let mut whitespace_stdin = std::io::Cursor::new(b" \n".to_vec());
    assert!(matches!(
        resolve_state(&decide_arguments(None, false), &mut whitespace_stdin),
        Err(DecideError::StateRequired)
    ));

    let mut empty_stdin = std::io::empty();
    assert!(matches!(
        resolve_state(&decide_arguments(Some("{broken"), true), &mut empty_stdin),
        Err(DecideError::StateNotJson { .. })
    ));

    let missing_state_path = PathBuf::from("this-state-file-does-not-exist.txt");
    let mut file_arguments = decide_arguments(None, false);
    file_arguments.state_file_path = Some(missing_state_path.clone());
    assert!(matches!(
        resolve_state(&file_arguments, &mut empty_stdin),
        Err(DecideError::InputFileUnreadable { file_path, .. })
            if file_path == missing_state_path
    ));
}
