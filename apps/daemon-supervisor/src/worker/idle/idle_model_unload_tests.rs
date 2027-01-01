use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio::time::Instant;

use ipc_protocol::{NeuralEnginePrefillStatus, NeuralEngineVisionState, NeuralEngineVisionStatus};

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

fn idle_worker_with_a_loaded_model() -> WorkerIdleness {
    WorkerIdleness {
        has_loaded_model: true,
        has_active_request: false,
        free_active_generation_permits: ACTIVE_GENERATION_SLOTS,
        free_generation_queue_permits: GENERATION_QUEUE_DEPTH,
    }
}

fn preparing(completed_program_count: u32) -> Option<NeuralEnginePreparationProgress> {
    Some(NeuralEnginePreparationProgress::Prefill {
        completed_program_count,
        is_waiting_to_measure: false,
    })
}

fn vision_compiling_status(
    loaded_bucket_count: u32,
    active_bucket_patches: Option<u32>,
) -> NeuralEngineVisionStatus {
    let mut status =
        NeuralEngineVisionStatus::ready(27, "fp16", vec![1_024, 2_304, 4_096], 830_000_000);
    status.state = NeuralEngineVisionState::Compiling;
    status.loaded_bucket_count = loaded_bucket_count;
    status.active_bucket_patches = active_bucket_patches;
    status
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
fn should_evaluate_idle_unload_due_across_span_boundaries_activity_and_live_reload() {
    let (mut idle_clock, shared_setting, started_at) = idle_clock_with_span(60);
    assert!(!idle_clock.is_unload_due(started_at + Duration::from_secs(59)));
    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(60)));
    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(61)));

    idle_clock.record_activity(started_at + Duration::from_secs(50));
    assert!(!idle_clock.is_unload_due(started_at));
    assert!(!idle_clock.is_unload_due(started_at + Duration::from_secs(100)));
    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(110)));

    shared_setting.store(600, Ordering::Relaxed);
    let checked_at = started_at + Duration::from_secs(170);
    assert!(!idle_clock.is_unload_due(checked_at));
    shared_setting.store(60, Ordering::Relaxed);
    assert!(idle_clock.is_unload_due(checked_at));

    let (disabled_clock, _disabled_setting, disabled_started_at) = idle_clock_with_span(0);
    assert!(!disabled_clock.is_unload_due(disabled_started_at + Duration::from_secs(7 * 86_400)));
}

#[test]
fn should_restart_and_publish_idle_clock_only_when_iterations_serve_activity() {
    let last_activity_clock_millis = Arc::new(AtomicU64::new(0));
    let started_at = Instant::now();
    let mut idle_clock = IdleModelUnloadClock::new(
        Arc::new(AtomicU64::new(60)),
        Arc::clone(&last_activity_clock_millis),
        started_at,
    );
    let published_at_start = last_activity_clock_millis.load(Ordering::Relaxed);
    assert!(published_at_start > 0);

    idle_clock.observe_iteration_end(false, started_at + Duration::from_secs(59));
    assert_eq!(
        last_activity_clock_millis.load(Ordering::Relaxed),
        published_at_start
    );
    assert!(idle_clock.is_unload_due(started_at + Duration::from_secs(60)));

    // A two-minute request whose only event lands at the end of the wait restarts from that event.
    let final_event_at = started_at + Duration::from_secs(120);
    idle_clock.observe_iteration_end(true, final_event_at);
    assert_eq!(
        last_activity_clock_millis.load(Ordering::Relaxed),
        idle_clock_millis(final_event_at)
    );
    assert!(!idle_clock.is_unload_due(final_event_at + Duration::from_secs(1)));
    assert!(idle_clock.is_unload_due(final_event_at + Duration::from_secs(60)));
}

#[test]
fn should_compute_remaining_unload_seconds_across_boundaries_and_disabled_states() {
    assert_eq!(idle_unload_remaining_seconds(0, 1_000_000, 1_010_000), None);
    assert_eq!(idle_unload_remaining_seconds(60, 0, 1_010_000), None);
    assert_eq!(
        idle_unload_remaining_seconds(60, 1_000_000, 1_000_000),
        Some(60)
    );
    assert_eq!(
        idle_unload_remaining_seconds(60, 1_000_000, 1_018_500),
        Some(42)
    );
    assert_eq!(
        idle_unload_remaining_seconds(60, 1_000_000, 1_090_000),
        Some(0)
    );
    assert_eq!(idle_unload_remaining_seconds(60, 2_000, 1_000), Some(60));
    assert_eq!(
        idle_unload_remaining_seconds(u64::MAX, 1, 1),
        Some(u64::MAX.saturating_mul(1000).div_ceil(1000))
    );
}

#[test]
fn should_allow_unload_only_when_model_is_loaded_and_all_slots_and_queues_are_free() {
    let base_idle_worker = idle_worker_with_a_loaded_model();
    assert!(base_idle_worker.is_free_to_unload());

    let blocked_states = [
        WorkerIdleness {
            has_loaded_model: false,
            ..base_idle_worker
        },
        WorkerIdleness {
            has_active_request: true,
            ..base_idle_worker
        },
        WorkerIdleness {
            free_active_generation_permits: 0,
            ..base_idle_worker
        },
        WorkerIdleness {
            free_generation_queue_permits: GENERATION_QUEUE_DEPTH - 1,
            ..base_idle_worker
        },
    ];

    for blocked_state in blocked_states {
        assert!(!blocked_state.is_free_to_unload());
    }
}

#[test]
fn should_hold_idle_unload_during_active_neural_engine_preparation_and_parse_status() {
    assert_eq!(
        NeuralEnginePreparationProgress::from_statuses(Some(&preparing_status(7, false)), None),
        preparing(7)
    );
    assert_eq!(
        NeuralEnginePreparationProgress::from_statuses(None, None),
        None
    );
    assert_eq!(
        NeuralEnginePreparationProgress::from_statuses(Some(&NeuralEnginePrefillStatus::Off), None),
        None
    );
    assert_eq!(
        NeuralEnginePreparationProgress::from_statuses(
            Some(&NeuralEnginePrefillStatus::Unavailable {
                reason: "only dense models are supported".to_owned(),
            }),
            None,
        ),
        None
    );

    let (mut unpreparing_clock, _unpreparing_setting, unpreparing_start) = idle_clock_with_span(60);
    unpreparing_clock
        .observe_background_preparation(None, unpreparing_start + Duration::from_secs(58));
    assert!(unpreparing_clock.is_unload_due(unpreparing_start + Duration::from_secs(60)));

    let (mut disabled_clock, _disabled_setting, disabled_start) = idle_clock_with_span(0);
    disabled_clock
        .observe_background_preparation(preparing(10), disabled_start + Duration::from_secs(58));
    assert!(!disabled_clock.is_unload_due(disabled_start + Duration::from_secs(7 * 86_400)));

    let (mut active_clock, _active_setting, started_at) = idle_clock_with_span(60);
    let preparation_ended_at = started_at + Duration::from_secs(58);
    active_clock.observe_background_preparation(preparing(56), preparation_ended_at);
    assert!(!active_clock.is_unload_due(started_at + Duration::from_secs(61)));

    active_clock.observe_background_preparation(None, started_at + Duration::from_secs(59));
    assert!(!active_clock.is_unload_due(preparation_ended_at + Duration::from_secs(59)));
    assert!(active_clock.is_unload_due(preparation_ended_at + Duration::from_secs(60)));
}

#[test]
fn should_release_stalled_neural_engine_preparation_and_rehold_on_progress() {
    let (mut advancing_clock, _advancing_setting, advancing_start) = idle_clock_with_span(60);
    let half_stall_bound = STALLED_PREPARATION_HOLD / 2;
    advancing_clock.observe_background_preparation(preparing(1), advancing_start);
    advancing_clock
        .observe_background_preparation(preparing(2), advancing_start + half_stall_bound);
    let after_initial_bound = advancing_start + half_stall_bound * 3 - Duration::from_secs(1);
    advancing_clock.observe_background_preparation(preparing(2), after_initial_bound);
    assert!(!advancing_clock.is_unload_due(after_initial_bound + Duration::from_secs(59)));

    let (mut stalled_clock, _stalled_setting, started_at) = idle_clock_with_span(60);
    stalled_clock.observe_background_preparation(preparing(10), started_at);
    stalled_clock.observe_background_preparation(
        preparing(10),
        started_at + STALLED_PREPARATION_HOLD - Duration::from_secs(1),
    );
    let at_stall_bound = started_at + STALLED_PREPARATION_HOLD;
    stalled_clock.observe_background_preparation(preparing(10), at_stall_bound);
    let past_stall_bound = at_stall_bound + Duration::from_secs(120);
    stalled_clock.observe_background_preparation(preparing(10), past_stall_bound);
    assert!(stalled_clock.is_unload_due(past_stall_bound));

    stalled_clock.observe_background_preparation(preparing(11), past_stall_bound);
    assert!(!stalled_clock.is_unload_due(past_stall_bound + Duration::from_secs(59)));

    let (mut measuring_clock, _measuring_setting, measuring_start) = idle_clock_with_span(60);
    measuring_clock.observe_background_preparation(preparing(56), measuring_start);
    let measuring_bound = measuring_start + STALLED_PREPARATION_HOLD;
    measuring_clock.observe_background_preparation(
        NeuralEnginePreparationProgress::from_statuses(Some(&preparing_status(56, true)), None),
        measuring_bound,
    );
    assert!(!measuring_clock.is_unload_due(measuring_bound + Duration::from_secs(59)));
}

#[test]
fn should_hold_idle_unload_while_vision_buckets_compile_and_release_when_ready_or_stalled() {
    let ready_vision =
        NeuralEngineVisionStatus::ready(27, "fp16", vec![1_024, 2_304, 4_096], 830_000_000);
    assert_eq!(
        NeuralEnginePreparationProgress::from_statuses(None, Some(&ready_vision)),
        None,
        "settled ready vision tower must not hold idle unload"
    );
    let mut encoding_vision = ready_vision.clone();
    encoding_vision.state = NeuralEngineVisionState::Encoding;
    assert_eq!(
        NeuralEnginePreparationProgress::from_statuses(None, Some(&encoding_vision)),
        None,
        "live encoding already holds an active request permit"
    );

    let compiling_first = vision_compiling_status(0, Some(1_024));
    let compiling_third = vision_compiling_status(2, Some(4_096));
    let progress_first =
        NeuralEnginePreparationProgress::from_statuses(None, Some(&compiling_first));
    let progress_third =
        NeuralEnginePreparationProgress::from_statuses(None, Some(&compiling_third));
    assert_eq!(
        progress_first,
        Some(NeuralEnginePreparationProgress::Vision {
            loaded_bucket_count: 0,
            active_bucket_patches: Some(1_024),
        })
    );

    let (mut clock, _setting, started_at) = idle_clock_with_span(60);
    clock.observe_background_preparation(progress_first, started_at + Duration::from_secs(20));
    clock.observe_background_preparation(progress_third, started_at + Duration::from_secs(58));
    assert!(
        !clock.is_unload_due(started_at + Duration::from_secs(70)),
        "idle unload must not kill the worker while bucket 4,096p is still compiling"
    );

    // Once all buckets settle to Ready, the 60s idle span starts cleanly.
    let settled_at = started_at + Duration::from_secs(75);
    clock.observe_background_preparation(None, settled_at);
    assert!(!clock.is_unload_due(started_at + Duration::from_secs(117)));
    assert!(clock.is_unload_due(started_at + Duration::from_secs(118)));

    // A stuck vision compile still releases after STALLED_PREPARATION_HOLD.
    let (mut stalled_clock, _stalled_setting, stall_start) = idle_clock_with_span(60);
    stalled_clock.observe_background_preparation(progress_third, stall_start);
    let past_stall = stall_start + STALLED_PREPARATION_HOLD + Duration::from_secs(120);
    stalled_clock.observe_background_preparation(progress_third, past_stall);
    assert!(stalled_clock.is_unload_due(past_stall));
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
