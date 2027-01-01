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
fn should_initialize_snapshots_without_load_in_flight_and_populate_unloading_fields_only_on_unload()
{
    for non_unloading_snapshot in [
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Loading),
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
        WorkerHealthSnapshot::ready_without_model(1),
        WorkerHealthSnapshot::ready_with_model(String::from("first-model"), no_capabilities()),
    ] {
        assert_eq!(non_unloading_snapshot.model_load_in_flight, None);
        assert_eq!(non_unloading_snapshot.unloading_model_id, None);
    }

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
    let named_unload = WorkerHealthSnapshot::unloading_model_with_memory_limits(
        Some(String::from("first-model")),
        40_000_000_000,
        30_000_000_000,
        1,
        None,
        Some(latest_memory_reading),
    );
    assert_eq!(named_unload.status, WorkerHealthStatus::Unloading);
    assert_eq!(named_unload.ready_model_id, None);
    assert_eq!(
        named_unload.unloading_model_id.as_deref(),
        Some("first-model")
    );
    assert_eq!(
        named_unload.machine_mlx_memory_ceiling_bytes,
        40_000_000_000
    );
    assert_eq!(named_unload.mlx_memory_ceiling_bytes, 30_000_000_000);
    assert_eq!(
        named_unload.latest_mlx_memory_snapshot,
        Some(latest_memory_reading)
    );
    assert_eq!(named_unload.model_load_in_flight, None);

    let unnamed_unload =
        WorkerHealthSnapshot::unloading_model_with_memory_limits(None, 0, 0, 1, None, None);
    assert_eq!(unnamed_unload.status, WorkerHealthStatus::Unloading);
    assert_eq!(unnamed_unload.ready_model_id, None);
    assert_eq!(unnamed_unload.unloading_model_id, None);
    assert_eq!(unnamed_unload.latest_mlx_memory_snapshot, None);
}

#[test]
fn should_publish_model_load_in_flight_and_clear_on_explicit_reset_or_worker_transitions() {
    let explicit_clear_snapshot = loading_snapshot_with_load_reported();
    assert_eq!(
        published_load(&explicit_clear_snapshot),
        Some(opening_report())
    );
    publish_model_load_in_flight(&explicit_clear_snapshot, None);
    assert_eq!(published_load(&explicit_clear_snapshot), None);

    for terminal_health_state in [
        WorkerHealthSnapshot::ready_with_model(String::from("first-model"), no_capabilities()),
        WorkerHealthSnapshot::ready_without_model(1),
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
    ] {
        let transitioning_snapshot = loading_snapshot_with_load_reported();
        publish_health(&transitioning_snapshot, terminal_health_state);
        assert_eq!(published_load(&transitioning_snapshot), None);
    }

    let previous_snapshot =
        WorkerHealthSnapshot::ready_with_model(String::from("first-model"), no_capabilities());
    let swap_snapshot = Arc::new(RwLock::new(previous_snapshot));
    publish_model_load_in_flight(&swap_snapshot, Some(opening_report()));
    let snapshot_during_swap = swap_snapshot.read().expect("snapshot reads").clone();
    let replacement_snapshot = WorkerHealthSnapshot::ready_with_replacement_model(
        String::from("second-model"),
        no_capabilities(),
        1,
        &snapshot_during_swap,
    );
    assert_eq!(replacement_snapshot.model_load_in_flight, None);
}

#[test]
fn should_clear_mid_request_compilation_load_report_when_prefill_progress_arrives_or_clears() {
    let prefill_snapshot = loading_snapshot_with_load_reported();
    publish_active_request_progress(
        &prefill_snapshot,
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
    assert_eq!(published_load(&prefill_snapshot), None);

    let cleared_progress_snapshot = loading_snapshot_with_load_reported();
    clear_active_request_progress(&cleared_progress_snapshot);
    assert_eq!(published_load(&cleared_progress_snapshot), None);
}
