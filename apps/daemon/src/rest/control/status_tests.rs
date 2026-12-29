//! Beside-source coverage for the pure status-label units. The JSON
//! attachment units are thin field mappings exercised by the REST
//! integration journeys.

use std::time::Duration;

use super::{expert_memory_mode_label, prompt_progress_elapsed_millis};
use ipc_protocol::ExpertMemoryMode;

#[test]
fn should_format_expert_memory_mode_labels_and_compute_prompt_progress_elapsed_across_boundaries() {
    assert_eq!(
        expert_memory_mode_label(ExpertMemoryMode::Resident),
        "resident"
    );
    assert_eq!(expert_memory_mode_label(ExpertMemoryMode::Hybrid), "hybrid");
    assert_eq!(expert_memory_mode_label(ExpertMemoryMode::Paged), "paged");

    assert_eq!(
        prompt_progress_elapsed_millis(4_096, 11_125, 2_000, Duration::from_millis(9_000)),
        9_000
    );
    assert_eq!(
        prompt_progress_elapsed_millis(10, 20, 1_000, Duration::from_millis(500)),
        1_000
    );
    assert_eq!(
        prompt_progress_elapsed_millis(20, 20, 1_158, Duration::from_millis(10_000)),
        1_158
    );
    assert_eq!(
        prompt_progress_elapsed_millis(0, 0, 0, Duration::from_millis(700)),
        0
    );
}

#[test]
fn should_report_neural_engine_session_facts_and_prewarm_in_flight_status() {
    let mut session_totals =
        crate::serving::neural_engine_session_totals::NeuralEngineSessionTotals::empty();
    session_totals.note_prefill_status(Some(&ipc_protocol::NeuralEnginePrefillStatus::Active {
        layer_program_count: 28,
        neural_engine_tokens_per_chunk: 960,
        chunk_token_count: 2_048,
        measured_memory_bytes: 1,
        measured_speed_percent: Some(128),
    }));
    session_totals.record_chunk(ipc_protocol::NeuralEngineChunkReport {
        placement: ipc_protocol::NeuralEngineChunkPlacement::BothEngines,
        chunk_token_count: 2_048,
        neural_engine_token_count: 960,
        elapsed_millis: 1_000,
        is_prompt_warm: true,
    });
    assert_eq!(
        super::neural_engine_session_facts(&session_totals),
        serde_json::json!({
            "prompt_token_count": 2_048,
            "neural_engine_token_count": 960,
            "estimated_saved_ms": 280,
            "last_chunk_placement": "both_engines",
        })
    );

    let worker_handle = crate::WorkerHandle::unavailable();
    let application_state =
        crate::application::ApplicationState::base(std::sync::Arc::new(worker_handle));
    let snapshot = crate::WorkerHealthSnapshot::ready_without_model(1);

    let mut idle_status_json = serde_json::json!({});
    super::attach_worker_memory_and_session_facts(
        &mut idle_status_json,
        &snapshot,
        &application_state,
    );
    assert!(idle_status_json["neural_engine_prewarm_in_flight"].is_null());

    *application_state
        .neural_engine_prewarm_in_flight
        .write()
        .expect("prewarm state write lock") = Some("Ternary-Bonsai-2-2B-ANE".to_owned());

    let mut active_status_json = serde_json::json!({});
    super::attach_worker_memory_and_session_facts(
        &mut active_status_json,
        &snapshot,
        &application_state,
    );
    assert_eq!(
        active_status_json["neural_engine_prewarm_in_flight"],
        serde_json::json!("Ternary-Bonsai-2-2B-ANE")
    );
}

#[test]
fn should_attach_idle_model_unload_span_and_suppress_countdown_when_unstarted_disabled_or_exempt() {
    let disabled_handle = crate::WorkerHandle::unavailable();
    let mut disabled_json = serde_json::json!({});
    super::attach_idle_model_unload(&mut disabled_json, &disabled_handle, false);
    assert_eq!(disabled_json["idle_model_unload"]["after_seconds"], 0);
    assert!(disabled_json["idle_model_unload"]["remaining_seconds"].is_null());

    let unstarted_handle = crate::WorkerHandle::unavailable();
    unstarted_handle.set_idle_model_unload_seconds(60);
    let mut unstarted_json = serde_json::json!({});
    super::attach_idle_model_unload(&mut unstarted_json, &unstarted_handle, false);
    assert_eq!(
        unstarted_json["idle_model_unload"],
        serde_json::json!({ "after_seconds": 60, "remaining_seconds": null })
    );

    let exempt_handle = crate::WorkerHandle::unavailable();
    exempt_handle.set_idle_model_unload_seconds(60);
    exempt_handle
        .idle_clock_last_activity_millis
        .store(1_000, std::sync::atomic::Ordering::Relaxed);
    let mut exempt_json = serde_json::json!({});
    super::attach_idle_model_unload(&mut exempt_json, &exempt_handle, true);
    assert_eq!(exempt_json["idle_model_unload"]["after_seconds"], 60);
    assert!(exempt_json["idle_model_unload"]["remaining_seconds"].is_null());
}

#[test]
fn should_attach_inactive_and_active_astro_ssd_prompt_cache_status_facts() {
    let mut snapshot = crate::WorkerHealthSnapshot::ready_without_model(1);
    let mut inactive_json = serde_json::json!({});
    super::attach_serving_and_astro_ssd_prompt_cache_facts(&mut inactive_json, &snapshot);
    assert_eq!(inactive_json["astro_ssd_prompt_cache"]["active"], false);

    snapshot.astro_ssd_prompt_cache_stats =
        Some(ipc_protocol::WorkerEvent::AstroSsdPromptCacheStats {
            astro_ssd_prompt_cache_hits: 3,
            astro_ssd_prompt_cache_misses: 1,
            astro_ssd_prompt_cache_tokens_saved: 512,
            astro_ssd_prompt_cache_block_token_count: 256,
            astro_ssd_prompt_cache_sequence_state_block_count: 2,
            astro_ssd_prompt_cache_boundary_state_snapshot_count: 1,
            astro_ssd_prompt_cache_visual_embedding_count: 0,
            astro_ssd_prompt_cache_total_size_bytes: 1_024,
            astro_ssd_prompt_cache_visual_embedding_total_size_bytes: 0,
            astro_ssd_prompt_cache_maximum_size_bytes: 4_096,
            astro_ssd_prompt_cache_visual_embedding_hits: 0,
            astro_ssd_prompt_cache_visual_embedding_misses: 0,
            astro_ssd_prompt_cache_visual_embedding_rows_loaded: 0,
            astro_ssd_prompt_cache_partial_tail_hits: 0,
        });
    let mut active_json = serde_json::json!({});
    super::attach_serving_and_astro_ssd_prompt_cache_facts(&mut active_json, &snapshot);
    assert_eq!(active_json["astro_ssd_prompt_cache"]["active"], true);
    assert_eq!(active_json["astro_ssd_prompt_cache"]["hits"], 3);
}
