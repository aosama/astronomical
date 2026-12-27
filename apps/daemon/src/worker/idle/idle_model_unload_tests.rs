use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio::time::Instant;

use ipc_protocol::NeuralEnginePrefillStatus;

use super::{
    IdleModelUnloadClock, NeuralEnginePreparationProgress, STALLED_PREPARATION_HOLD,
    WorkerIdleness, idle_clock_millis, idle_unload_remaining_seconds,
};
use crate::worker::handle::{ACTIVE_GENERATION_SLOTS, GENERATION_QUEUE_DEPTH};

fn idle_clock_with_span(
    idle_model_unload_seconds: u64,
) -> (IdleModelUnloadClock, Arc<AtomicU64>, Instant) {
    let shared_setting = Arc::new(AtomicU64::new(idle_model_unload_seconds));
    let started_at = Instant::now();
    (
        IdleModelUnloadClock::new(
            Arc::clone(&shared_setting),
            Arc::new(AtomicU64::new(0)),
            started_at,
        ),
        shared_setting,
        started_at,
    )
}

#[test]
fn should_be_due_once_the_configured_span_has_passed_without_activity() {
    let (idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);

    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(61)));
}

#[test]
fn should_not_be_due_before_the_configured_span_has_passed() {
    let (idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);

    assert!(!idle_clock.is_unload_due(started_at + Duration::from_secs(59)));
}

#[test]
fn should_be_due_exactly_at_the_configured_span() {
    let (idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);

    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(60)));
}

#[test]
fn should_never_be_due_when_the_span_is_zero() {
    let (idle_clock, _shared_setting, started_at) = idle_clock_with_span(0);

    assert!(!idle_clock.is_unload_due(started_at + Duration::from_secs(7 * 24 * 60 * 60)));
}

#[test]
fn should_restart_the_clock_when_a_request_is_served() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);

    idle_clock.record_activity(started_at + Duration::from_secs(50));

    assert!(!idle_clock.is_unload_due(started_at + Duration::from_secs(100)));
    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(110)));
}

#[test]
fn should_follow_a_live_change_of_the_shared_setting() {
    let (idle_clock, shared_setting, started_at) = idle_clock_with_span(600);
    let checked_at = started_at + Duration::from_secs(120);
    assert!(!idle_clock.is_unload_due(checked_at));

    shared_setting.store(60, Ordering::Relaxed);

    assert!(idle_clock.is_unload_due(checked_at));
}

#[test]
fn should_not_be_due_when_the_check_time_is_before_the_last_activity() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(1);
    idle_clock.record_activity(started_at + Duration::from_secs(10));

    assert!(!idle_clock.is_unload_due(started_at));
}

fn idle_worker_with_a_loaded_model() -> WorkerIdleness {
    WorkerIdleness {
        has_loaded_model: true,
        has_active_request: false,
        free_active_generation_permits: ACTIVE_GENERATION_SLOTS,
        free_generation_queue_permits: GENERATION_QUEUE_DEPTH,
    }
}

#[test]
fn should_be_free_to_unload_a_loaded_model_when_nothing_is_running_or_queued() {
    assert!(idle_worker_with_a_loaded_model().is_free_to_unload());
}

#[test]
fn should_not_unload_when_no_model_is_loaded() {
    let worker_idleness = WorkerIdleness {
        has_loaded_model: false,
        ..idle_worker_with_a_loaded_model()
    };

    assert!(!worker_idleness.is_free_to_unload());
}

#[test]
fn should_not_unload_while_a_request_is_active() {
    let worker_idleness = WorkerIdleness {
        has_active_request: true,
        ..idle_worker_with_a_loaded_model()
    };

    assert!(!worker_idleness.is_free_to_unload());
}

#[test]
fn should_not_unload_while_a_request_holds_the_generation_slot() {
    let worker_idleness = WorkerIdleness {
        free_active_generation_permits: 0,
        ..idle_worker_with_a_loaded_model()
    };

    assert!(!worker_idleness.is_free_to_unload());
}

#[test]
fn should_not_unload_while_even_one_request_waits_in_the_queue() {
    let worker_idleness = WorkerIdleness {
        free_generation_queue_permits: GENERATION_QUEUE_DEPTH - 1,
        ..idle_worker_with_a_loaded_model()
    };

    assert!(!worker_idleness.is_free_to_unload());
}

#[test]
fn should_start_the_idle_span_from_the_last_event_of_a_long_request() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);
    // A two-minute image whose only event lands at the end of the wait.
    let final_event_at = started_at + Duration::from_secs(120);

    idle_clock.observe_iteration_end(true, final_event_at);

    assert!(!idle_clock.is_unload_due(final_event_at + Duration::from_secs(1)));
    assert!(idle_clock.is_unload_due(final_event_at + Duration::from_secs(60)));
}

#[test]
fn should_leave_the_clock_alone_after_an_iteration_that_served_nothing() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);

    idle_clock.observe_iteration_end(false, started_at + Duration::from_secs(59));

    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(60)));
}

#[test]
fn should_count_down_the_seconds_left_rounding_up() {
    assert_eq!(
        idle_unload_remaining_seconds(60, 1_000_000, 1_000_000),
        Some(60)
    );
    assert_eq!(
        idle_unload_remaining_seconds(60, 1_000_000, 1_018_500),
        Some(42)
    );
}

#[test]
fn should_report_zero_once_the_span_has_passed() {
    assert_eq!(
        idle_unload_remaining_seconds(60, 1_000_000, 1_090_000),
        Some(0)
    );
}

#[test]
fn should_report_no_countdown_when_unloading_is_off_or_the_clock_never_ran() {
    assert_eq!(idle_unload_remaining_seconds(0, 1_000_000, 1_010_000), None);
    assert_eq!(idle_unload_remaining_seconds(60, 0, 1_010_000), None);
}

#[test]
fn should_publish_only_restarts_of_the_clock() {
    let last_activity_clock_millis = Arc::new(AtomicU64::new(0));
    let mut idle_clock = IdleModelUnloadClock::new(
        Arc::new(AtomicU64::new(60)),
        Arc::clone(&last_activity_clock_millis),
        Instant::now(),
    );
    let published_at_start = last_activity_clock_millis.load(Ordering::Relaxed);
    assert!(
        published_at_start > 0,
        "starting the clock publishes a time"
    );

    idle_clock.observe_iteration_end(false, Instant::now());
    assert_eq!(
        last_activity_clock_millis.load(Ordering::Relaxed),
        published_at_start
    );
}

#[test]
fn should_publish_the_time_of_a_request_that_ended() {
    let last_activity_clock_millis = Arc::new(AtomicU64::new(0));
    let started_at = Instant::now();
    let mut idle_clock = IdleModelUnloadClock::new(
        Arc::new(AtomicU64::new(60)),
        Arc::clone(&last_activity_clock_millis),
        started_at,
    );
    let request_ended_at = started_at + Duration::from_secs(30);

    idle_clock.observe_iteration_end(true, request_ended_at);

    assert_eq!(
        last_activity_clock_millis.load(Ordering::Relaxed),
        idle_clock_millis(request_ended_at)
    );
}

#[test]
fn should_give_the_full_span_when_the_check_lands_before_the_last_activity() {
    assert_eq!(idle_unload_remaining_seconds(60, 2_000, 1_000), Some(60));
}

#[test]
fn should_saturate_rather_than_overflow_for_the_largest_span() {
    assert_eq!(
        idle_unload_remaining_seconds(u64::MAX, 1, 1),
        Some(u64::MAX.saturating_mul(1000).div_ceil(1000))
    );
}

fn preparing(completed_program_count: u32) -> Option<NeuralEnginePreparationProgress> {
    Some(NeuralEnginePreparationProgress {
        completed_program_count,
        is_waiting_to_measure: false,
    })
}

fn preparing_status(
    completed_program_count: u32,
    is_waiting_to_measure: bool,
) -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::Preparing {
        completed_program_count,
        total_program_count: 56,
        elapsed_ms: 1_000,
        estimated_remaining_ms: None,
        is_waiting_to_measure,
    }
}

#[test]
fn should_not_be_due_while_neural_engine_programs_are_preparing() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);

    idle_clock.observe_background_preparation(preparing(10), started_at + Duration::from_secs(58));

    assert!(!idle_clock.is_unload_due(started_at + Duration::from_secs(61)));
}

#[test]
fn should_count_the_span_from_the_end_of_preparation() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);
    let preparation_ended_at = started_at + Duration::from_secs(58);
    idle_clock.observe_background_preparation(preparing(56), preparation_ended_at);
    idle_clock.observe_background_preparation(None, started_at + Duration::from_secs(59));

    assert!(!idle_clock.is_unload_due(preparation_ended_at + Duration::from_secs(59)));
    assert!(idle_clock.is_unload_due(preparation_ended_at + Duration::from_secs(60)));
}

#[test]
fn should_leave_the_clock_alone_when_nothing_is_preparing() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);

    idle_clock.observe_background_preparation(None, started_at + Duration::from_secs(58));

    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(60)));
}

#[test]
fn should_still_never_be_due_with_a_zero_span_after_preparation() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(0);

    idle_clock.observe_background_preparation(preparing(10), started_at + Duration::from_secs(58));

    assert!(!idle_clock.is_unload_due(started_at + Duration::from_secs(7 * 24 * 60 * 60)));
}

#[test]
fn should_keep_holding_while_the_preparation_advances_past_the_stall_bound() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);
    let half_the_stall_bound = STALLED_PREPARATION_HOLD / 2;

    idle_clock.observe_background_preparation(preparing(1), started_at);
    idle_clock.observe_background_preparation(preparing(2), started_at + half_the_stall_bound);
    let long_after_the_first_check = started_at + half_the_stall_bound * 3 - Duration::from_secs(1);
    idle_clock.observe_background_preparation(preparing(2), long_after_the_first_check);

    assert!(!idle_clock.is_unload_due(long_after_the_first_check + Duration::from_secs(59)));
}

#[test]
fn should_stop_holding_a_preparation_that_has_made_no_progress_for_the_stall_bound() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);
    idle_clock.observe_background_preparation(preparing(10), started_at);
    let just_inside_the_bound = started_at + STALLED_PREPARATION_HOLD - Duration::from_secs(1);
    idle_clock.observe_background_preparation(preparing(10), just_inside_the_bound);

    let at_the_bound = started_at + STALLED_PREPARATION_HOLD;
    idle_clock.observe_background_preparation(preparing(10), at_the_bound);
    let well_past_the_bound = at_the_bound + Duration::from_secs(120);
    idle_clock.observe_background_preparation(preparing(10), well_past_the_bound);

    assert!(
        idle_clock.is_unload_due(well_past_the_bound),
        "a stuck preparation must not keep the model loaded"
    );
}

#[test]
fn should_hold_again_when_a_stalled_preparation_resumes() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);
    idle_clock.observe_background_preparation(preparing(10), started_at);
    let past_the_bound = started_at + STALLED_PREPARATION_HOLD + Duration::from_secs(120);
    idle_clock.observe_background_preparation(preparing(10), past_the_bound);

    idle_clock.observe_background_preparation(preparing(11), past_the_bound);

    assert!(!idle_clock.is_unload_due(past_the_bound + Duration::from_secs(59)));
}

#[test]
fn should_count_waiting_to_measure_as_progress() {
    let (mut idle_clock, _shared_setting, started_at) = idle_clock_with_span(60);
    idle_clock.observe_background_preparation(preparing(56), started_at);
    let at_the_bound = started_at + STALLED_PREPARATION_HOLD;

    idle_clock.observe_background_preparation(
        NeuralEnginePreparationProgress::from_status(Some(&preparing_status(56, true))),
        at_the_bound,
    );

    assert!(!idle_clock.is_unload_due(at_the_bound + Duration::from_secs(59)));
}

#[test]
fn should_read_progress_only_from_a_preparing_status() {
    assert_eq!(
        NeuralEnginePreparationProgress::from_status(Some(&preparing_status(7, false))),
        preparing(7)
    );
    assert_eq!(NeuralEnginePreparationProgress::from_status(None), None);
    assert_eq!(
        NeuralEnginePreparationProgress::from_status(Some(&NeuralEnginePrefillStatus::Off)),
        None
    );
    assert_eq!(
        NeuralEnginePreparationProgress::from_status(Some(
            &NeuralEnginePrefillStatus::Unavailable {
                reason: "only dense models are supported".to_owned(),
            }
        )),
        None
    );
}

#[test]
fn should_exempt_pure_ane_bundles_from_idle_unload_and_allow_mlx_bundles() {
    let scratch = tempfile::tempdir().expect("tempdir");
    let ane_dir = scratch.path().join("bonsai-4b-ane");
    let mlx_dir = scratch.path().join("qwen4-mlx");
    std::fs::create_dir_all(&ane_dir).expect("ane dir");
    std::fs::create_dir_all(&mlx_dir).expect("mlx dir");
    std::fs::write(
        ane_dir.join(config::BONSAI_ANE_MANIFEST_FILE_NAME),
        b"{\"format_version\":1}",
    )
    .expect("write ane manifest");

    let mut base_policy = crate::config::config_reload_tests::sample_runtime_model_policy();
    base_policy.model_directory = ane_dir;
    let mut mlx_policy = base_policy.clone();
    mlx_policy.model_directory = mlx_dir;

    let mut catalog = std::collections::HashMap::new();
    catalog.insert("bonsai-4b-ane".to_owned(), base_policy);
    catalog.insert("qwen4-mlx".to_owned(), mlx_policy);

    assert!(super::is_loaded_model_pure_neural_engine(
        Some("bonsai-4b-ane"),
        &catalog
    ));
    assert!(!super::is_loaded_model_pure_neural_engine(
        Some("qwen4-mlx"),
        &catalog
    ));
    assert!(!super::is_loaded_model_pure_neural_engine(
        Some("unknown-model"),
        &catalog
    ));
    assert!(!super::is_loaded_model_pure_neural_engine(None, &catalog));
}
