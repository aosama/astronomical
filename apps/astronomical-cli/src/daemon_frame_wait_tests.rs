use std::time::Duration;

use ipc_protocol::{DaemonWorkerStatus, ModelLoadInFlight};
use tokio::time::Instant;

use super::DaemonWorkWatch;
use crate::{DaemonStatusSnapshot, formatting::MODEL_LOAD_LINE};

const LOAD_STALL_BOUND: Duration = Duration::from_secs(10);

fn load_report(model_id: &str) -> ModelLoadInFlight {
    ModelLoadInFlight::for_model(model_id)
}

fn status_reporting(
    model_load_in_flight: Option<ModelLoadInFlight>,
    request_progress_count: u64,
) -> DaemonStatusSnapshot {
    DaemonStatusSnapshot {
        worker_status: DaemonWorkerStatus::Ready,
        ready_model_id: None,
        unloading_model_id: None,
        default_model_id: None,
        model_load_in_flight,
        request_progress_count,
        neural_engine_prefill: None,
        draft_model: None,
        last_reply_drafting: None,
    }
}

/// Whether the load counts at `heard_at`, discarding what the watch writes to stderr.
fn counts_load(
    daemon_work_watch: &mut DaemonWorkWatch,
    model_load_in_flight: Option<&ModelLoadInFlight>,
    heard_at: Instant,
) -> bool {
    daemon_work_watch.note_load_report(
        model_load_in_flight,
        heard_at,
        LOAD_STALL_BOUND,
        &mut Vec::new(),
    )
}

#[test]
fn should_track_model_load_stall_bounds_and_restarts_across_models_and_clears() {
    let mut daemon_work_watch = DaemonWorkWatch::default();
    let first_load = load_report("first-model");
    let first_heard_at = Instant::now();

    assert!(counts_load(
        &mut daemon_work_watch,
        Some(&first_load),
        first_heard_at
    ));
    assert!(counts_load(
        &mut daemon_work_watch,
        Some(&first_load),
        first_heard_at + LOAD_STALL_BOUND - Duration::from_millis(1)
    ));
    assert!(!counts_load(
        &mut daemon_work_watch,
        Some(&first_load),
        first_heard_at + LOAD_STALL_BOUND
    ));

    assert!(counts_load(
        &mut daemon_work_watch,
        Some(&load_report("second-model")),
        first_heard_at + LOAD_STALL_BOUND * 2
    ));

    counts_load(
        &mut daemon_work_watch,
        None,
        first_heard_at + LOAD_STALL_BOUND * 2,
    );
    assert!(counts_load(
        &mut daemon_work_watch,
        Some(&first_load),
        first_heard_at + LOAD_STALL_BOUND * 4
    ));
}

#[test]
fn should_draw_and_terminate_model_load_lines_across_clears_and_frames() {
    let first_load = load_report("first-model");
    let heard_at = Instant::now();

    let mut single_cycle_watch = DaemonWorkWatch::default();
    let mut single_cycle_stderr = Vec::new();
    for reported_load in [
        Some(&first_load),
        Some(&first_load),
        None,
        None,
        Some(&first_load),
        None,
    ] {
        single_cycle_watch.note_load_report(
            reported_load,
            heard_at,
            LOAD_STALL_BOUND,
            &mut single_cycle_stderr,
        );
    }
    assert_eq!(
        String::from_utf8(single_cycle_stderr).expect("the line is text"),
        format!("\r{MODEL_LOAD_LINE}\n\r{MODEL_LOAD_LINE}\n")
    );

    // No poll saw the report clear when a frame arrived inside one poll interval.
    let mut frame_interrupted_watch = DaemonWorkWatch::default();
    let mut frame_interrupted_stderr = Vec::new();
    frame_interrupted_watch.note_load_report(
        Some(&first_load),
        heard_at,
        LOAD_STALL_BOUND,
        &mut frame_interrupted_stderr,
    );
    frame_interrupted_watch.forget_load_after_frame(&mut frame_interrupted_stderr);
    assert!(frame_interrupted_watch.note_load_report(
        Some(&first_load),
        heard_at + LOAD_STALL_BOUND * 2,
        LOAD_STALL_BOUND,
        &mut frame_interrupted_stderr,
    ));
    assert_eq!(
        String::from_utf8(frame_interrupted_stderr).expect("the line is text"),
        format!("\r{MODEL_LOAD_LINE}\n\r{MODEL_LOAD_LINE}")
    );
}

#[test]
fn should_pad_and_finish_live_stderr_lines_without_spurious_blank_lines() {
    let mut daemon_work_watch = DaemonWorkWatch::default();
    let mut stderr = Vec::new();

    daemon_work_watch.finish_live_line(&mut stderr);
    assert!(
        stderr.is_empty(),
        "a fast answer must not gain a blank line"
    );

    daemon_work_watch.draw_live_line("twelve chars", &mut stderr);
    daemon_work_watch.draw_live_line("short", &mut stderr);
    daemon_work_watch.finish_live_line(&mut stderr);
    daemon_work_watch.finish_live_line(&mut stderr);

    assert_eq!(
        String::from_utf8(stderr).expect("the line is text"),
        "\rtwelve chars\rshort       \n"
    );
}

#[test]
fn should_detect_daemon_activity_from_active_loads_and_request_progress_deltas() {
    let mut progress_watch = DaemonWorkWatch::default();
    assert!(!progress_watch.reports_request_progress(41));
    assert!(progress_watch.reports_request_progress(42));
    assert!(!progress_watch.reports_request_progress(42));
    assert!(progress_watch.reports_request_progress(0));

    let mut idle_daemon_watch = DaemonWorkWatch::default();
    let heard_at = Instant::now();
    for _status_poll in 0..2 {
        assert!(!idle_daemon_watch.has_heard_from_daemon(
            &status_reporting(None, 41),
            heard_at,
            LOAD_STALL_BOUND,
            &mut Vec::new(),
        ));
    }

    let mut active_daemon_watch = DaemonWorkWatch::default();
    let stalled_load = Some(load_report("first-model"));
    assert!(active_daemon_watch.has_heard_from_daemon(
        &status_reporting(stalled_load.clone(), 41),
        heard_at,
        LOAD_STALL_BOUND,
        &mut Vec::new(),
    ));
    assert!(active_daemon_watch.has_heard_from_daemon(
        &status_reporting(stalled_load, 42),
        heard_at + LOAD_STALL_BOUND * 2,
        LOAD_STALL_BOUND,
        &mut Vec::new(),
    ));
}
