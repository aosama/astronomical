//! The load report a daemon publishes, and that it never outlives its load.

use std::sync::{Arc, RwLock};

use ipc_protocol::ModelLoadInFlight;

use super::health_test_support::no_capabilities;
use super::{
    ActiveRequestProgress, WorkerHealthSnapshot, WorkerHealthStatus, clear_active_request_progress,
    publish_active_request_progress, publish_health, publish_model_load_in_flight,
};

fn opening_report() -> ModelLoadInFlight {
    ModelLoadInFlight::for_model("next-model")
}

fn loading_snapshot_with_load_reported() -> Arc<RwLock<WorkerHealthSnapshot>> {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));
    publish_model_load_in_flight(&health_snapshot, Some(opening_report()));
    health_snapshot
}

fn published_load(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
) -> Option<ModelLoadInFlight> {
    health_snapshot
        .read()
        .expect("the snapshot reads")
        .model_load_in_flight
        .clone()
}

#[test]
fn should_start_with_no_load_reported() {
    let unavailable_snapshot = WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Loading);
    let idle_snapshot = WorkerHealthSnapshot::ready_without_model(1);
    let ready_snapshot =
        WorkerHealthSnapshot::ready_with_model(String::from("first-model"), no_capabilities());

    assert_eq!(unavailable_snapshot.model_load_in_flight, None);
    assert_eq!(idle_snapshot.model_load_in_flight, None);
    assert_eq!(ready_snapshot.model_load_in_flight, None);
}

#[test]
fn should_name_the_model_being_freed_while_unloading() {
    let latest_memory_reading = ipc_protocol::WorkerMlxMemorySnapshot {
        source: ipc_protocol::MlxMemorySnapshotSource::IdlePoll,
        active_memory_bytes: 8_000_000_000,
        mlx_buffer_cache_bytes: 0,
        peak_memory_bytes: 8_000_000_000,
        expert_payload_bytes: 0,
        model_core_payload_bytes: 7_000_000_000,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    };
    let unloading_snapshot = WorkerHealthSnapshot::unloading_model_with_memory_limits(
        Some(String::from("first-model")),
        40_000_000_000,
        30_000_000_000,
        1,
        None,
        Some(latest_memory_reading),
    );

    assert_eq!(unloading_snapshot.status, WorkerHealthStatus::Unloading);
    assert_eq!(unloading_snapshot.ready_model_id, None);
    assert_eq!(
        unloading_snapshot.unloading_model_id.as_deref(),
        Some("first-model")
    );
    assert_eq!(
        unloading_snapshot.machine_mlx_memory_ceiling_bytes,
        40_000_000_000
    );
    assert_eq!(unloading_snapshot.mlx_memory_ceiling_bytes, 30_000_000_000);
    assert_eq!(
        unloading_snapshot.latest_mlx_memory_snapshot,
        Some(latest_memory_reading)
    );
    assert_eq!(unloading_snapshot.model_load_in_flight, None);
}

#[test]
fn should_still_say_unloading_when_the_model_name_was_not_read() {
    let unloading_snapshot =
        WorkerHealthSnapshot::unloading_model_with_memory_limits(None, 0, 0, 1, None, None);

    assert_eq!(unloading_snapshot.status, WorkerHealthStatus::Unloading);
    assert_eq!(unloading_snapshot.ready_model_id, None);
    assert_eq!(unloading_snapshot.unloading_model_id, None);
    assert_eq!(unloading_snapshot.latest_mlx_memory_snapshot, None);
}

#[test]
fn should_carry_no_unloading_model_outside_an_unload() {
    let ready_snapshot =
        WorkerHealthSnapshot::ready_with_model(String::from("first-model"), no_capabilities());
    let idle_snapshot = WorkerHealthSnapshot::ready_without_model(1);
    let unavailable_snapshot = WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable);

    assert_eq!(ready_snapshot.unloading_model_id, None);
    assert_eq!(idle_snapshot.unloading_model_id, None);
    assert_eq!(unavailable_snapshot.unloading_model_id, None);
}

#[test]
fn should_publish_the_newest_report() {
    let health_snapshot = loading_snapshot_with_load_reported();

    assert_eq!(published_load(&health_snapshot), Some(opening_report()));
}

#[test]
fn should_clear_on_request() {
    let health_snapshot = loading_snapshot_with_load_reported();

    publish_model_load_in_flight(&health_snapshot, None);

    assert_eq!(published_load(&health_snapshot), None);
}

#[test]
fn should_clear_when_the_model_becomes_ready() {
    let health_snapshot = loading_snapshot_with_load_reported();

    publish_health(
        &health_snapshot,
        WorkerHealthSnapshot::ready_with_model(String::from("first-model"), no_capabilities()),
    );

    assert_eq!(published_load(&health_snapshot), None);
}

#[test]
fn should_clear_when_a_failed_load_leaves_the_worker_idle() {
    let health_snapshot = loading_snapshot_with_load_reported();

    publish_health(
        &health_snapshot,
        WorkerHealthSnapshot::ready_without_model(1),
    );

    assert_eq!(published_load(&health_snapshot), None);
}

#[test]
fn should_clear_when_the_worker_is_lost() {
    let health_snapshot = loading_snapshot_with_load_reported();

    publish_health(
        &health_snapshot,
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
    );

    assert_eq!(published_load(&health_snapshot), None);
}

#[test]
fn should_clear_when_a_replacement_model_is_ready() {
    let previous_snapshot =
        WorkerHealthSnapshot::ready_with_model(String::from("first-model"), no_capabilities());
    let health_snapshot = Arc::new(RwLock::new(previous_snapshot.clone()));
    publish_model_load_in_flight(&health_snapshot, Some(opening_report()));
    let snapshot_during_swap = health_snapshot.read().expect("the snapshot reads").clone();

    let replacement_snapshot = WorkerHealthSnapshot::ready_with_replacement_model(
        String::from("second-model"),
        no_capabilities(),
        1,
        &snapshot_during_swap,
    );

    assert_eq!(replacement_snapshot.model_load_in_flight, None);
}

#[test]
fn should_clear_mid_request_compilation_report_when_prefill_progress_arrives() {
    let health_snapshot = loading_snapshot_with_load_reported();

    publish_active_request_progress(
        &health_snapshot,
        ActiveRequestProgress::Prefill {
            prompt_processing_phase: ipc_protocol::WorkerPromptProcessingPhase::Target,
            processed_tokens: 128,
            total_tokens: 256,
            request_started_at: tokio::time::Instant::now(),
            elapsed_millis: 50,
            completed_prefill_chunk_tokens: Some(128),
            prompt_layer_progress: None,
        },
    );

    assert_eq!(published_load(&health_snapshot), None);
}

#[test]
fn should_clear_mid_request_compilation_report_when_request_progress_clears() {
    let health_snapshot = loading_snapshot_with_load_reported();

    clear_active_request_progress(&health_snapshot);

    assert_eq!(published_load(&health_snapshot), None);
}
