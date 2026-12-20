use std::sync::{Arc, RwLock};

use ipc_protocol::{NeuralEnginePrefillStatus, RequestId, WorkerEvent};

use super::{CancellationEventReaction, is_progress_of_request, react_to_cancellation_event};
use crate::worker::health::{WorkerHealthSnapshot, WorkerHealthStatus};

fn first_decode_of(request_number: u64) -> WorkerEvent {
    WorkerEvent::FirstDecodeCompleted {
        request_id: RequestId::new(request_number),
        elapsed_millis: 1,
    }
}

#[test]
fn should_recognize_progress_of_the_request_being_cancelled() {
    assert!(is_progress_of_request(
        &first_decode_of(7),
        RequestId::new(7)
    ));
}

#[test]
fn should_not_recognize_progress_of_another_request() {
    assert!(!is_progress_of_request(
        &first_decode_of(8),
        RequestId::new(7)
    ));
}

#[test]
fn should_not_treat_an_event_without_a_request_as_progress() {
    let prefill_event = WorkerEvent::NeuralEnginePrefillChanged {
        neural_engine_prefill: NeuralEnginePrefillStatus::Off,
    };

    assert!(!is_progress_of_request(&prefill_event, RequestId::new(7)));
}

#[test]
fn should_publish_a_neural_engine_status_found_during_a_cancellation() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));
    let preparing = NeuralEnginePrefillStatus::Preparing {
        completed_program_count: 1,
        total_program_count: 2,
        elapsed_ms: 1,
        estimated_remaining_ms: None,
        is_waiting_to_measure: false,
    };

    let reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::NeuralEnginePrefillChanged {
            neural_engine_prefill: preparing.clone(),
        },
        RequestId::new(7),
        false,
    )
    .expect("this event is expected during a cancellation");

    assert!(matches!(reaction, CancellationEventReaction::KeepDraining));
    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot reads")
            .neural_engine_prefill,
        Some(preparing)
    );
}

#[test]
fn should_count_a_chunk_that_finishes_during_a_cancellation() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));

    let reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::NeuralEngineChunkFinished {
            report: ipc_protocol::NeuralEngineChunkReport {
                placement: ipc_protocol::NeuralEngineChunkPlacement::BothEngines,
                chunk_token_count: 2_048,
                neural_engine_token_count: 960,
                elapsed_millis: 350,
                is_prompt_warm: true,
            },
        },
        RequestId::new(7),
        false,
    )
    .expect("this event is expected during a cancellation");

    assert!(matches!(reaction, CancellationEventReaction::KeepDraining));
    let totals = health_snapshot
        .read()
        .expect("the snapshot reads")
        .serving_session
        .neural_engine
        .clone();
    assert_eq!(totals.neural_engine_token_count, 960);
    assert_eq!(totals.prompt_token_count, 2_048);
}

#[test]
fn should_refuse_progress_of_another_request_during_a_cancellation() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));

    assert!(
        react_to_cancellation_event(
            &health_snapshot,
            first_decode_of(8),
            RequestId::new(7),
            false,
        )
        .is_err()
    );
}

fn loading_health_snapshot() -> Arc<RwLock<WorkerHealthSnapshot>> {
    Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )))
}

fn training_progress_of(request_number: u64) -> WorkerEvent {
    WorkerEvent::DecisionTrainingProgress {
        request_id: RequestId::new(request_number),
        stage: decision_contract::decision_training_job::DecisionTrainingStage::Training,
        completed: 3,
        total: 36,
    }
}

#[test]
fn should_drain_a_cancelled_trainings_progress_and_failure_then_take_its_finalization() {
    let health_snapshot = loading_health_snapshot();
    let cancelled_request = RequestId::new(7);
    let drained_events = [
        training_progress_of(7),
        WorkerEvent::DecisionsFailed {
            request_id: cancelled_request,
            reason: decision_contract::DecisionFailure::invalid_request(
                "the training was cancelled",
            ),
        },
    ];
    for drained_event in drained_events {
        let reaction =
            react_to_cancellation_event(&health_snapshot, drained_event, cancelled_request, true)
                .expect("a cancelled training's own events are expected");
        assert!(matches!(reaction, CancellationEventReaction::KeepDraining));
    }

    let reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::DecisionsFinalized {
            request_id: cancelled_request,
            elapsed_millis: 12,
            mlx_memory_snapshot: None,
        },
        cancelled_request,
        true,
    )
    .expect("the finalization acknowledges the cancel");

    assert!(matches!(reaction, CancellationEventReaction::Acknowledged));
}

#[test]
fn should_refuse_another_requests_training_progress_during_a_cancellation() {
    assert!(
        react_to_cancellation_event(
            &loading_health_snapshot(),
            training_progress_of(8),
            RequestId::new(7),
            true,
        )
        .is_err()
    );
}

#[test]
fn should_refuse_training_progress_while_cancelling_a_chat_request() {
    // A chat request has no stepped finalization, so a training's event
    // there means the worker is answering something it was never asked.
    assert!(
        react_to_cancellation_event(
            &loading_health_snapshot(),
            training_progress_of(7),
            RequestId::new(7),
            false,
        )
        .is_err()
    );
}

#[test]
fn should_publish_prompt_processing_chunk_changed_during_a_cancellation() {
    let health_snapshot = loading_health_snapshot();
    let chunk_report = ipc_protocol::PromptProcessingChunkReport {
        chunk_tokens: 2_048,
        reason: ipc_protocol::PromptProcessingChunkReason::ModelWithoutExperts,
    };

    let reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::PromptProcessingChunkChanged {
            prompt_processing_chunk: chunk_report,
        },
        RequestId::new(7),
        false,
    )
    .expect("in-flight prompt chunk settlement must not kill a healthy worker during cancellation");

    assert!(matches!(reaction, CancellationEventReaction::KeepDraining));
    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot reads")
            .prompt_processing_chunk,
        Some(chunk_report)
    );
}

#[test]
fn should_preserve_all_loaded_model_metadata_and_clear_load_in_flight_on_cancellation_ack() {
    let health_snapshot = loading_health_snapshot();
    let chunk_report = ipc_protocol::PromptProcessingChunkReport {
        chunk_tokens: 4_096,
        reason: ipc_protocol::PromptProcessingChunkReason::ExpertModelOnM5OrNewer,
    };
    let prefill_status = NeuralEnginePrefillStatus::Off;
    crate::worker::health::publish_prompt_processing_chunk(&health_snapshot, Some(chunk_report));
    crate::worker::health::publish_neural_engine_prefill(
        &health_snapshot,
        Some(prefill_status.clone()),
    );

    let reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: ipc_protocol::ModelLoadInFlight::unnamed(),
        },
        RequestId::new(7),
        false,
    )
    .expect("lazy in-flight metadata updates should be accepted during cancellation");

    assert!(matches!(reaction, CancellationEventReaction::KeepDraining));
    {
        let published_snapshot = health_snapshot.read().expect("the snapshot reads");
        assert_eq!(
            published_snapshot.prompt_processing_chunk,
            Some(chunk_report)
        );
        assert_eq!(
            published_snapshot.neural_engine_prefill,
            Some(prefill_status.clone())
        );
        assert!(published_snapshot.model_load_in_flight.is_some());
    }

    let ack_reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::Failed {
            request_id: RequestId::new(7),
            reason: ipc_protocol::ChatGenerationFailureReason::InvalidRequest {
                reason: "cancelled".to_owned(),
            },
        },
        RequestId::new(7),
        false,
    )
    .expect("the cancelled request failure acknowledges the cancel");

    assert!(matches!(
        ack_reaction,
        CancellationEventReaction::Acknowledged
    ));
    let published_snapshot = health_snapshot.read().expect("the snapshot reads");
    assert!(published_snapshot.model_load_in_flight.is_none());
    assert_eq!(
        published_snapshot.prompt_processing_chunk,
        Some(chunk_report)
    );
    assert_eq!(
        published_snapshot.neural_engine_prefill,
        Some(prefill_status)
    );
}

#[test]
fn should_publish_and_clear_mlx_memory_sample_during_a_cancellation() {
    let health_snapshot = loading_health_snapshot();
    let memory_sample = ipc_protocol::WorkerMlxMemorySnapshot {
        source: ipc_protocol::MlxMemorySnapshotSource::DecodeSubmitted,
        active_memory_bytes: 1_073_741_824,
        mlx_buffer_cache_bytes: 0,
        peak_memory_bytes: 2_147_483_648,
        expert_payload_bytes: 0,
        model_core_payload_bytes: 0,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    };

    let publish_reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::MlxMemorySample {
            mlx_memory_snapshot: Some(memory_sample),
            expert_residency: None,
        },
        RequestId::new(7),
        false,
    )
    .expect("memory sample should keep draining during cancellation");
    assert!(matches!(
        publish_reaction,
        CancellationEventReaction::KeepDraining
    ));
    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot reads")
            .latest_mlx_memory_snapshot,
        Some(memory_sample)
    );

    let clear_reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::MlxMemorySample {
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        RequestId::new(7),
        false,
    )
    .expect("empty memory sample should clear prior snapshot during cancellation");
    assert!(matches!(
        clear_reaction,
        CancellationEventReaction::KeepDraining
    ));
    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot reads")
            .latest_mlx_memory_snapshot,
        None
    );
}

#[test]
fn should_reject_control_plane_acks_and_lifecycle_events_during_a_cancellation() {
    let unexpected_events = [
        WorkerEvent::MlxMemoryLimitChanged {
            effective_mlx_memory_ceiling_bytes: 32_212_254_720,
            minimum_mlx_memory_ceiling_bytes: 25_769_803_776,
            expert_memory_mode: ipc_protocol::ExpertMemoryMode::Resident,
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        WorkerEvent::MlxMemoryLimitRejected {
            requested_mlx_memory_ceiling_bytes: 10_737_418_240,
            minimum_mlx_memory_ceiling_bytes: 25_769_803_776,
            machine_mlx_memory_ceiling_bytes: 51_539_607_552,
            reason: "below minimum".to_owned(),
        },
        WorkerEvent::AstroSsdPromptCacheCleared {
            model_id: None,
            blocks_removed: 0,
            bytes_freed: 0,
        },
    ];

    for unexpected_event in unexpected_events {
        let cancellation_error = react_to_cancellation_event(
            &loading_health_snapshot(),
            unexpected_event,
            RequestId::new(7),
            false,
        )
        .expect_err("control-plane acks and waited-for lifecycle events must fail cancellation");

        assert!(matches!(
            cancellation_error,
            crate::WorkerControlError::UnexpectedCancellationEvent { request_id: 7, .. }
        ));
    }
}

fn generation_finalized_of(request_number: u64) -> WorkerEvent {
    WorkerEvent::GenerationFinalized {
        request_id: RequestId::new(request_number),
        expert_memory_mode: None,
        mlx_memory_snapshot: None,
        expert_residency: None,
    }
}

#[test]
fn should_accept_matching_generation_finalized_during_chat_cancellation() {
    let health_snapshot = loading_health_snapshot();
    let finalized_sample = ipc_protocol::WorkerMlxMemorySnapshot {
        source: ipc_protocol::MlxMemorySnapshotSource::DecodeSubmitted,
        active_memory_bytes: 536_870_912,
        mlx_buffer_cache_bytes: 0,
        peak_memory_bytes: 1_073_741_824,
        expert_payload_bytes: 0,
        model_core_payload_bytes: 0,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    };
    let reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::GenerationFinalized {
            request_id: RequestId::new(7),
            expert_memory_mode: None,
            mlx_memory_snapshot: Some(finalized_sample),
            expert_residency: None,
        },
        RequestId::new(7),
        false,
    )
    .expect("matching chat finalization should keep draining until terminal ack");

    assert!(matches!(reaction, CancellationEventReaction::KeepDraining));
    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot reads")
            .latest_mlx_memory_snapshot,
        Some(finalized_sample)
    );
}

#[test]
fn should_reject_mismatched_or_stepped_chat_events_during_cancellation() {
    for (event, expects_stepped_finalization) in [
        (generation_finalized_of(8), false),
        (generation_finalized_of(7), true),
        (first_decode_of(7), true),
        (
            WorkerEvent::Failed {
                request_id: RequestId::new(7),
                reason: ipc_protocol::ChatGenerationFailureReason::InvalidRequest {
                    reason: "stray".to_owned(),
                },
            },
            true,
        ),
    ] {
        let cancellation_error = react_to_cancellation_event(
            &loading_health_snapshot(),
            event,
            RequestId::new(7),
            expects_stepped_finalization,
        )
        .expect_err("mismatched or stray chat event during stepped cancellation must fail");

        assert!(matches!(
            cancellation_error,
            crate::WorkerControlError::UnexpectedCancellationEvent { request_id: 7, .. }
        ));
    }
}

#[test]
fn should_accept_health_publications_and_reject_unexpected_events_during_recovery() {
    let chunk_event = WorkerEvent::PromptProcessingChunkChanged {
        prompt_processing_chunk: ipc_protocol::PromptProcessingChunkReport {
            chunk_tokens: 2_048,
            reason: ipc_protocol::PromptProcessingChunkReason::ModelWithoutExperts,
        },
    };
    super::validate_non_handshake_recovery_event(&chunk_event)
        .expect("PromptProcessingChunkChanged should be accepted during recovery startup");

    let unexpected_error =
        super::validate_non_handshake_recovery_event(&WorkerEvent::AstroSsdPromptCacheCleared {
            model_id: None,
            blocks_removed: 0,
            bytes_freed: 0,
        })
        .expect_err("waited-for lifecycle events must fail recovery startup");
    assert!(matches!(
        unexpected_error,
        crate::WorkerControlError::WorkerProtocolViolation { .. }
    ));
}

#[test]
fn should_drain_transcription_and_embeddings_events_during_cancellation_without_killing_worker() {
    let finalized_sample = ipc_protocol::WorkerMlxMemorySnapshot {
        source: ipc_protocol::MlxMemorySnapshotSource::Finalized,
        active_memory_bytes: 256,
        peak_memory_bytes: 512,
        mlx_buffer_cache_bytes: 0,
        expert_payload_bytes: 0,
        model_core_payload_bytes: 256,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    };
    let health_snapshot = loading_health_snapshot();

    // TranscriptionCompleted drains; TranscriptionFinalized acknowledges and publishes snapshot.
    let mid_reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::TranscriptionCompleted {
            request_id: RequestId::new(11),
            text: "cancelled".to_owned(),
            detected_language: Some("en".to_owned()),
            duration_seconds: 1.0,
            elapsed_millis: 40,
        },
        RequestId::new(11),
        true,
    )
    .expect("in-flight TranscriptionCompleted must drain cleanly");
    assert!(matches!(
        mid_reaction,
        CancellationEventReaction::KeepDraining
    ));

    let ack_reaction = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::TranscriptionFinalized {
            request_id: RequestId::new(11),
            elapsed_millis: 40,
            mlx_memory_snapshot: Some(finalized_sample),
        },
        RequestId::new(11),
        true,
    )
    .expect("TranscriptionFinalized must acknowledge cancellation");
    assert!(matches!(
        ack_reaction,
        CancellationEventReaction::Acknowledged
    ));
    assert_eq!(
        health_snapshot
            .read()
            .expect("snapshot reads")
            .latest_mlx_memory_snapshot,
        Some(finalized_sample)
    );

    // Pre-existing Embeddings cancellation path also drains and acknowledges cleanly.
    let emb_mid = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::EmbeddingsCompleted {
            request_id: RequestId::new(12),
            embeddings: vec![vec![0.1, 0.2]],
            input_token_counts: vec![2],
            elapsed_millis: 10,
        },
        RequestId::new(12),
        true,
    )
    .expect("in-flight EmbeddingsCompleted must drain cleanly");
    assert!(matches!(emb_mid, CancellationEventReaction::KeepDraining));

    let emb_ack = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::EmbeddingsFinalized {
            request_id: RequestId::new(12),
            elapsed_millis: 10,
            mlx_memory_snapshot: Some(finalized_sample),
        },
        RequestId::new(12),
        true,
    )
    .expect("EmbeddingsFinalized must acknowledge cancellation");
    assert!(matches!(emb_ack, CancellationEventReaction::Acknowledged));
}

#[test]
fn should_preserve_existing_memory_snapshot_when_cancelled_coresident_speech_finalizes_without_snapshot()
 {
    let existing_chat_sample = ipc_protocol::WorkerMlxMemorySnapshot {
        source: ipc_protocol::MlxMemorySnapshotSource::Finalized,
        active_memory_bytes: 512,
        peak_memory_bytes: 1024,
        mlx_buffer_cache_bytes: 0,
        expert_payload_bytes: 0,
        model_core_payload_bytes: 512,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    };
    let health_snapshot = loading_health_snapshot();
    health_snapshot
        .write()
        .expect("snapshot writes")
        .latest_mlx_memory_snapshot = Some(existing_chat_sample);

    let ack = react_to_cancellation_event(
        &health_snapshot,
        WorkerEvent::SpeechFinalized {
            request_id: RequestId::new(19),
            elapsed_millis: 15,
            mlx_memory_snapshot: None,
        },
        RequestId::new(19),
        true,
    )
    .expect("co-resident SpeechFinalized without snapshot must acknowledge cancellation");
    assert!(matches!(ack, CancellationEventReaction::Acknowledged));
    assert_eq!(
        health_snapshot
            .read()
            .expect("snapshot reads")
            .latest_mlx_memory_snapshot,
        Some(existing_chat_sample)
    );
}
