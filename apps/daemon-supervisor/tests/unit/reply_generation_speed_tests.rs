//! The last finished reply's writing speed for the currently loaded model, as
//! the daemon publishes it (#3340).

use std::sync::{Arc, RwLock};

use daemon_supervisor::serving::serving_session_snapshot::CompletedRequestWork;
use ipc_protocol::WorkerModelCapabilities;

use daemon_supervisor::worker::health::{WorkerHealthSnapshot, record_serving_session};

fn ready_health_snapshot(model_id: &str) -> Arc<RwLock<WorkerHealthSnapshot>> {
    Arc::new(RwLock::new(WorkerHealthSnapshot::ready_with_model(
        model_id.to_owned(),
        WorkerModelCapabilities::default(),
    )))
}

fn reply_work(generated_token_count: u16, generation_elapsed_millis: u64) -> CompletedRequestWork {
    CompletedRequestWork {
        prompt_token_count: 64,
        astro_ssd_prompt_cache_restored_token_count: 0,
        computed_prompt_token_count: 64,
        generated_token_count,
        prefill_elapsed_millis: 100,
        generation_elapsed_millis,
    }
}

#[test]
fn should_report_no_last_reply_speed_before_any_reply_finishes() {
    let health_snapshot = ready_health_snapshot("bonsai-4b");
    let published = health_snapshot.read().expect("the snapshot is readable");
    assert_eq!(published.last_reply_generation_tok_per_second, None);
}

#[test]
fn should_keep_the_last_reply_speed_independent_of_the_session_average() {
    let health_snapshot = ready_health_snapshot("bonsai-27b");
    record_serving_session(&health_snapshot, reply_work(100, 2_000));
    record_serving_session(&health_snapshot, reply_work(250, 1_000));

    let published = health_snapshot.read().expect("the snapshot is readable");
    assert_eq!(published.last_reply_generation_tok_per_second, Some(250.0));
    assert!(
        (published.serving_session.average_generation_tok_per_second - 350.0 / 3.0).abs() < 1e-9,
        "the session average stays weighted across all replies in the daemon session"
    );
}

#[test]
fn should_clear_last_reply_speed_when_a_reply_measures_zero_tokens_or_zero_time() {
    let health_snapshot = ready_health_snapshot("bonsai-4b");
    record_serving_session(&health_snapshot, reply_work(200, 1_000));
    record_serving_session(&health_snapshot, reply_work(0, 500));
    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot is readable")
            .last_reply_generation_tok_per_second,
        None
    );

    record_serving_session(&health_snapshot, reply_work(200, 1_000));
    record_serving_session(&health_snapshot, reply_work(50, 0));
    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot is readable")
            .last_reply_generation_tok_per_second,
        None
    );
}

#[test]
fn should_clear_last_reply_speed_on_model_replacement_while_keeping_session_average() {
    let health_snapshot = ready_health_snapshot("bonsai-27b");
    record_serving_session(&health_snapshot, reply_work(120, 2_000));
    let previous = health_snapshot
        .read()
        .expect("the snapshot is readable")
        .clone();
    assert_eq!(previous.last_reply_generation_tok_per_second, Some(60.0));

    let replacement = WorkerHealthSnapshot::ready_with_replacement_model(
        "bonsai-4b".to_owned(),
        WorkerModelCapabilities::default(),
        1,
        &previous,
    );
    assert_eq!(replacement.last_reply_generation_tok_per_second, None);
    assert_eq!(
        replacement
            .serving_session
            .average_generation_tok_per_second,
        60.0
    );
}
