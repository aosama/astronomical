//! Unit contracts for reading a System One request body before any model,
//! lock or queue is touched.

use axum::http::StatusCode;
use decision_contract::DecisionFailure;
use decision_contract::OrderedJsonValue;
use decision_contract::decision_training_job::DecisionTrainingStage;

use super::{decisions_reply_response, parse_system_one_request};
use crate::{DecisionsExecutionError, DecisionsOutput};

fn rejection_status(request_body: &str) -> StatusCode {
    match parse_system_one_request(request_body.as_bytes()) {
        Ok(_) => panic!("the body should have been rejected: {request_body}"),
        Err(rejection_response) => rejection_response.status(),
    }
}

#[test]
fn should_parse_system_one_requests_preserving_state_key_order_and_optional_model() {
    let complete_request = parse_system_one_request(
        br#"{"model": "decider", "state": {"b": 1, "a": 2}, "questions": {"q": {"type": "noul"}}}"#,
    )
    .unwrap_or_else(|_| panic!("a complete body should parse"));
    assert_eq!(complete_request.requested_model.as_deref(), Some("decider"));
    let state_keys: Vec<&str> = complete_request
        .state
        .as_object()
        .expect("the state should stay an object")
        .iter()
        .map(|state_member| state_member.key.as_str())
        .collect();
    assert_eq!(state_keys, ["b", "a"]);
    assert!(complete_request.questions.member("q").is_some());

    for model_omitted_body in [
        &br#"{"state": "s", "questions": {}}"#[..],
        &br#"{"model": null, "state": "s", "questions": {}}"#[..],
    ] {
        let parsed_request = parse_system_one_request(model_omitted_body)
            .unwrap_or_else(|_| panic!("missing or null model should parse"));
        assert_eq!(parsed_request.requested_model, None);
    }

    let extra_fields_request = parse_system_one_request(
        br#"{"state": "s", "questions": {}, "temperature": 0.2, "stream": false}"#,
    )
    .unwrap_or_else(|_| panic!("unknown fields should be ignored"));
    assert_eq!(
        extra_fields_request.state,
        OrderedJsonValue::Text("s".to_owned())
    );

    let empty_state_request = parse_system_one_request(br#"{"state": "", "questions": {}}"#)
        .unwrap_or_else(|_| panic!("an empty state is still a state"));
    assert_eq!(
        empty_state_request.state,
        OrderedJsonValue::Text(String::new())
    );
}

#[test]
fn should_reject_malformed_incomplete_or_blank_model_system_one_bodies() {
    for invalid_body in [
        "{not json",
        r#"["state"]"#,
        r#"{"questions": {}}"#,
        r#"{"state": "s"}"#,
        r#"{"model": 7, "state": "s", "questions": {}}"#,
        r#"{"model": "  ", "state": "s", "questions": {}}"#,
    ] {
        assert_eq!(rejection_status(invalid_body), StatusCode::BAD_REQUEST);
    }
}

#[test]
fn should_map_decisions_worker_replies_and_failures_to_http_statuses() {
    let answered_response = decisions_reply_response(
        "decider",
        7,
        Some(Ok(DecisionsOutput::Answered {
            question_outcomes: Vec::new(),
            input_token_count: 12,
            elapsed_millis: 3,
        })),
    );
    assert_eq!(answered_response.status(), StatusCode::OK);

    let closed_channel_response = decisions_reply_response("decider", 7, None);
    assert_eq!(
        closed_channel_response.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );

    let stray_training_response = decisions_reply_response(
        "decider",
        7,
        Some(Ok(DecisionsOutput::TrainingProgress {
            stage: DecisionTrainingStage::Reading,
            completed: 1,
            total: 4,
        })),
    );
    assert_eq!(
        stray_training_response.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );

    let busy_response = decisions_reply_response(
        "decider",
        7,
        Some(Err(DecisionsExecutionError::WorkerFailure(
            DecisionFailure::EngineBusy,
        ))),
    );
    assert_eq!(busy_response.status(), StatusCode::TOO_MANY_REQUESTS);

    let invalid_response = decisions_reply_response(
        "decider",
        7,
        Some(Err(DecisionsExecutionError::WorkerFailure(
            DecisionFailure::InvalidRequest {
                reason: "question q has no options".to_owned(),
            },
        ))),
    );
    assert_eq!(invalid_response.status(), StatusCode::BAD_REQUEST);
}
