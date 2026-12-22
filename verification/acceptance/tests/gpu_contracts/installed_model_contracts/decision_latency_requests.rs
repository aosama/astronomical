//! The questions and the timed request every decision-model latency
//! measurement (Clef, Kev, Laya) sends, so each engine is timed on the same
//! workload and only the state and limits differ between them.

use std::time::Instant;

use decision_contract::{
    DecisionQuestion, HeadInputRequest, OrderedJsonValue, parse_system_one_questions,
};
use model_serving::DecisionEngine;

pub(super) fn questions_of_count(question_count: usize) -> Vec<DecisionQuestion> {
    let subjects = [
        "death", "love", "a sword", "the sea", "a feud", "night", "a prince", "poison", "a letter",
        "a tomb",
    ];
    let mut question_members = Vec::with_capacity(question_count);
    for question_index in 0..question_count {
        question_members.push(format!(
            r#""q{question_index}": {{"type": "noul", "instructions": "Does the passage mention {}?"}}"#,
            subjects[question_index % subjects.len()]
        ));
    }
    let questions: OrderedJsonValue =
        serde_json::from_str(&format!("{{{}}}", question_members.join(",")))
            .expect("the measurement questions are well formed");
    parse_system_one_questions(&questions).expect("the measurement questions are valid")
}

/// Summary of timed requests for one question count in a decision-model sweep.
pub(super) struct QuestionCountLatencySummary {
    pub(super) question_count: usize,
    pub(super) input_token_count: u32,
    pub(super) median_milliseconds: f64,
    pub(super) fastest_milliseconds: f64,
    pub(super) slowest_milliseconds: f64,
}

const PROGRESS_INTERVAL_SECONDS: f64 = 5.0;

/// Runs a timed sweep across `question_counts`, printing ETA progress every
/// five seconds and invoking `on_question_count_measured` after each count.
pub(super) fn measure_question_count_latencies<Engine: DecisionEngine>(
    decision_engine: &mut Engine,
    state: &OrderedJsonValue,
    question_counts: &[usize],
    timed_requests_per_question_count: usize,
    log_prefix: &str,
    expected_input_token_count: Option<u32>,
    mut on_question_count_measured: impl FnMut(&mut Engine, &QuestionCountLatencySummary),
) {
    assert!(
        timed_requests_per_question_count > 0,
        "at least one timed request is required per question count"
    );
    let request_total = question_counts.len() * timed_requests_per_question_count;
    let measurement_started_at = Instant::now();
    let mut last_report_seconds = 0.0;
    let mut requests_done = 0;
    for &question_count in question_counts {
        let mut request_milliseconds = Vec::with_capacity(timed_requests_per_question_count);
        let mut input_token_count = 0;
        for _timed_request in 0..timed_requests_per_question_count {
            let (request_elapsed_milliseconds, input_tokens) =
                timed_request_milliseconds(decision_engine, state, question_count);
            if let Some(expected_tokens) = expected_input_token_count {
                assert_eq!(input_tokens, expected_tokens);
            }
            request_milliseconds.push(request_elapsed_milliseconds);
            input_token_count = input_tokens;
            requests_done += 1;
            let elapsed_seconds = measurement_started_at.elapsed().as_secs_f64();
            if elapsed_seconds - last_report_seconds >= PROGRESS_INTERVAL_SECONDS {
                last_report_seconds = elapsed_seconds;
                eprintln!(
                    "[{log_prefix}] progress requests={requests_done}/{request_total} percent={:.0} eta_seconds={:.0}",
                    100.0 * requests_done as f64 / request_total as f64,
                    elapsed_seconds / requests_done as f64 * (request_total - requests_done) as f64
                );
            }
        }
        request_milliseconds.sort_by(f64::total_cmp);
        let question_count_summary = QuestionCountLatencySummary {
            question_count,
            input_token_count,
            median_milliseconds: request_milliseconds[timed_requests_per_question_count / 2],
            fastest_milliseconds: request_milliseconds[0],
            slowest_milliseconds: request_milliseconds[timed_requests_per_question_count - 1],
        };
        on_question_count_measured(decision_engine, &question_count_summary);
    }
}

/// One request's wall time in milliseconds and the tokens the engine read.
pub(super) fn timed_request_milliseconds(
    decision_engine: &mut impl DecisionEngine,
    state: &OrderedJsonValue,
    question_count: usize,
) -> (f64, u32) {
    let questions = questions_of_count(question_count);
    let request_started_at = Instant::now();
    let decision_output = decision_engine
        .decide(state, &questions, HeadInputRequest::Omit)
        .expect("the timed request should be answered");
    assert_eq!(decision_output.question_outcomes.len(), question_count);
    (
        request_started_at.elapsed().as_secs_f64() * 1_000.0,
        decision_output.input_token_count,
    )
}
