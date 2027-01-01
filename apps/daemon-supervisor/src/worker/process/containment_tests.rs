use std::sync::{Arc, RwLock};

use ipc_protocol::{NeuralEnginePrefillStatus, RequestId, WorkerEvent};

use super::{CancellationEventReaction, is_progress_of_request, react_to_cancellation_event};
use crate::worker::health::{WorkerHealthSnapshot, WorkerHealthStatus};

fn loading_health_snapshot() -> Arc<RwLock<WorkerHealthSnapshot>> {
    Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )))
}

fn first_decode_of(request_number: u64) -> WorkerEvent {
    WorkerEvent::FirstDecodeCompleted {
        request_id: RequestId::new(request_number),
        elapsed_millis: 1,
    }
}

fn training_progress_of(request_number: u64) -> WorkerEvent {
    WorkerEvent::DecisionTrainingProgress {
        request_id: RequestId::new(request_number),
        stage: decision_contract::decision_training_job::DecisionTrainingStage::Training,
        completed: 3,
        total: 36,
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

fn sample_mlx_snapshot(
    source: ipc_protocol::MlxMemorySnapshotSource,
    active_memory_bytes: u64,
    peak_memory_bytes: u64,
) -> ipc_protocol::WorkerMlxMemorySnapshot {
    ipc_protocol::WorkerMlxMemorySnapshot {
        source,
        active_memory_bytes,
        mlx_buffer_cache_bytes: 0,
        peak_memory_bytes,
        expert_payload_bytes: 0,
        model_core_payload_bytes: active_memory_bytes,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    }
}

fn assert_drains(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    worker_event: WorkerEvent,
    cancelled_request_id: RequestId,
    expects_stepped_finalization: bool,
) {
    let reaction = react_to_cancellation_event(
        health_snapshot,
        worker_event,
        cancelled_request_id,
        expects_stepped_finalization,
    )
    .expect("cancellation event must keep draining");
    assert!(matches!(reaction, CancellationEventReaction::KeepDraining));
}

fn assert_acknowledges(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    worker_event: WorkerEvent,
    cancelled_request_id: RequestId,
    expects_stepped_finalization: bool,
) {
    let reaction = react_to_cancellation_event(
        health_snapshot,
        worker_event,
        cancelled_request_id,
        expects_stepped_finalization,
    )
    .expect("cancellation event must acknowledge");
    assert!(matches!(reaction, CancellationEventReaction::Acknowledged));
}

#[test]
fn should_classify_request_progress_and_validate_recovery_startup_events() {
    assert!(is_progress_of_request(
        &first_decode_of(7),
        RequestId::new(7)
    ));
    assert!(!is_progress_of_request(
        &first_decode_of(8),
        RequestId::new(7)
    ));
    let prefill_event = WorkerEvent::NeuralEnginePrefillChanged {
        neural_engine_prefill: NeuralEnginePrefillStatus::Off,
    };
    assert!(!is_progress_of_request(&prefill_event, RequestId::new(7)));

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
fn should_publish_unsolicited_health_and_memory_updates_while_draining_cancellation() {
    let health_snapshot = loading_health_snapshot();
    let preparing_status = NeuralEnginePrefillStatus::Preparing {
        completed_program_count: 1,
        total_program_count: 2,
        elapsed_ms: 1,
        estimated_remaining_ms: None,
        is_waiting_to_measure: false,
    };
    let chunk_report = ipc_protocol::PromptProcessingChunkReport {
        chunk_tokens: 2_048,
        reason: ipc_protocol::PromptProcessingChunkReason::ModelWithoutExperts,
    };
    let memory_sample = sample_mlx_snapshot(
        ipc_protocol::MlxMemorySnapshotSource::DecodeSubmitted,
        1_073_741_824,
        2_147_483_648,
    );

    for background_event in [
        WorkerEvent::NeuralEnginePrefillChanged {
            neural_engine_prefill: preparing_status.clone(),
        },
        WorkerEvent::NeuralEngineChunkFinished {
            report: ipc_protocol::NeuralEngineChunkReport {
                placement: ipc_protocol::NeuralEngineChunkPlacement::BothEngines,
                chunk_token_count: 2_048,
                neural_engine_token_count: 960,
                elapsed_millis: 350,
                is_prompt_warm: true,
            },
        },
        WorkerEvent::PromptProcessingChunkChanged {
            prompt_processing_chunk: chunk_report,
        },
        WorkerEvent::MlxMemorySample {
            mlx_memory_snapshot: Some(memory_sample),
            expert_residency: None,
        },
    ] {
        assert_drains(&health_snapshot, background_event, RequestId::new(7), false);
    }

    {
        let published = health_snapshot.read().expect("snapshot reads");
        assert_eq!(published.neural_engine_prefill, Some(preparing_status));
        assert_eq!(published.prompt_processing_chunk, Some(chunk_report));
        assert_eq!(published.latest_mlx_memory_snapshot, Some(memory_sample));
        assert_eq!(
            published
                .serving_session
                .neural_engine
                .neural_engine_token_count,
            960
        );
        assert_eq!(
            published.serving_session.neural_engine.prompt_token_count,
            2_048
        );
    }

    let empty_sample = WorkerEvent::MlxMemorySample {
        mlx_memory_snapshot: None,
        expert_residency: None,
    };
    assert_drains(&health_snapshot, empty_sample, RequestId::new(7), false);
    assert_eq!(
        health_snapshot
            .read()
            .expect("snapshot reads")
            .latest_mlx_memory_snapshot,
        None
    );
}

#[test]
fn should_preserve_loaded_metadata_and_clear_load_in_flight_when_chat_cancellation_acknowledges() {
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
    let finalized_sample = sample_mlx_snapshot(
        ipc_protocol::MlxMemorySnapshotSource::DecodeSubmitted,
        536_870_912,
        1_073_741_824,
    );

    for in_flight_event in [
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: ipc_protocol::ModelLoadInFlight::unnamed(),
        },
        WorkerEvent::GenerationFinalized {
            request_id: RequestId::new(7),
            expert_memory_mode: None,
            mlx_memory_snapshot: Some(finalized_sample),
            expert_residency: None,
        },
    ] {
        assert_drains(&health_snapshot, in_flight_event, RequestId::new(7), false);
    }
    assert!(
        health_snapshot
            .read()
            .expect("reads")
            .model_load_in_flight
            .is_some()
    );

    let cancelled_failure = WorkerEvent::Failed {
        request_id: RequestId::new(7),
        reason: ipc_protocol::ChatGenerationFailureReason::InvalidRequest {
            reason: "cancelled".to_owned(),
        },
    };
    assert_acknowledges(
        &health_snapshot,
        cancelled_failure,
        RequestId::new(7),
        false,
    );

    let published = health_snapshot.read().expect("reads");
    assert!(published.model_load_in_flight.is_none());
    assert_eq!(published.prompt_processing_chunk, Some(chunk_report));
    assert_eq!(published.neural_engine_prefill, Some(prefill_status));
    assert_eq!(published.latest_mlx_memory_snapshot, Some(finalized_sample));
}

#[test]
fn should_drain_and_acknowledge_stepped_training_cancellation() {
    let health_snapshot = loading_health_snapshot();
    let cancelled_request = RequestId::new(7);
    for drained_event in [
        training_progress_of(7),
        WorkerEvent::DecisionsFailed {
            request_id: cancelled_request,
            reason: decision_contract::DecisionFailure::invalid_request(
                "the training was cancelled",
            ),
        },
    ] {
        assert_drains(&health_snapshot, drained_event, cancelled_request, true);
    }

    assert_acknowledges(
        &health_snapshot,
        WorkerEvent::DecisionsFinalized {
            request_id: cancelled_request,
            elapsed_millis: 12,
            mlx_memory_snapshot: None,
        },
        cancelled_request,
        true,
    );
}

#[test]
fn should_drain_and_acknowledge_transcription_embeddings_and_coresident_speech_cancellations() {
    let finalized_sample =
        sample_mlx_snapshot(ipc_protocol::MlxMemorySnapshotSource::Finalized, 256, 512);
    let health_snapshot = loading_health_snapshot();

    assert_drains(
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
    );
    assert_acknowledges(
        &health_snapshot,
        WorkerEvent::TranscriptionFinalized {
            request_id: RequestId::new(11),
            elapsed_millis: 40,
            mlx_memory_snapshot: Some(finalized_sample),
        },
        RequestId::new(11),
        true,
    );
    assert_eq!(
        health_snapshot
            .read()
            .expect("reads")
            .latest_mlx_memory_snapshot,
        Some(finalized_sample)
    );

    assert_drains(
        &health_snapshot,
        WorkerEvent::EmbeddingsCompleted {
            request_id: RequestId::new(12),
            embeddings: vec![vec![0.1, 0.2]],
            input_token_counts: vec![2],
            elapsed_millis: 10,
        },
        RequestId::new(12),
        true,
    );
    let existing_chat_sample =
        sample_mlx_snapshot(ipc_protocol::MlxMemorySnapshotSource::Finalized, 512, 1024);
    assert_acknowledges(
        &health_snapshot,
        WorkerEvent::EmbeddingsFinalized {
            request_id: RequestId::new(12),
            elapsed_millis: 10,
            mlx_memory_snapshot: Some(existing_chat_sample),
        },
        RequestId::new(12),
        true,
    );

    assert_acknowledges(
        &health_snapshot,
        WorkerEvent::SpeechFinalized {
            request_id: RequestId::new(19),
            elapsed_millis: 15,
            mlx_memory_snapshot: None,
        },
        RequestId::new(19),
        true,
    );
    assert_eq!(
        health_snapshot
            .read()
            .expect("reads")
            .latest_mlx_memory_snapshot,
        Some(existing_chat_sample)
    );
}

fn prompt_preparation_progress_of(
    request_number: u64,
    stage: ipc_protocol::PromptPreparationStage,
) -> WorkerEvent {
    WorkerEvent::PromptPreparationProgress {
        request_id: RequestId::new(request_number),
        stage,
        completed_units: 12,
        total_units: 108,
        elapsed_millis: 450,
    }
}

fn sample_chat_progress_events(request_id: RequestId) -> [WorkerEvent; 9] {
    let request_number = request_id.value();
    [
        WorkerEvent::Output {
            request_id,
            sequence_number: 1,
            generated_token_count: 1,
            outputs: Vec::new(),
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        prompt_preparation_progress_of(
            request_number,
            ipc_protocol::PromptPreparationStage::RestoringAstroSsdPromptCache,
        ),
        prompt_preparation_progress_of(
            request_number,
            ipc_protocol::PromptPreparationStage::EncodingImages,
        ),
        WorkerEvent::PrefillProgress {
            request_id,
            prompt_processing_phase: ipc_protocol::WorkerPromptProcessingPhase::Target,
            processed_tokens: 4_096,
            total_tokens: 8_192,
            elapsed_millis: 200,
            forward_prefill_chunk_elapsed_millis: None,
            completed_prefill_chunk_tokens: None,
            mlx_memory_snapshot: None,
            expert_residency: None,
            prompt_layer_progress: None,
        },
        WorkerEvent::GenerationPreparationStarted {
            request_id,
            expert_residency: None,
            mlx_memory_snapshot: None,
        },
        WorkerEvent::GenerationProgress {
            request_id,
            generated_token_count: 1,
            maximum_output_tokens: Some(64),
            elapsed_millis: 20,
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        first_decode_of(request_number),
        WorkerEvent::PromptWorkReuse {
            request_id,
            prompt_work_reuse: ipc_protocol::WorkerPromptWorkReuse::default(),
        },
        WorkerEvent::DraftingReport {
            request_id,
            drafting: ipc_protocol::RequestDraftingStatistics::default(),
        },
    ]
}

#[test]
fn should_drain_prompt_preparation_progress_and_all_chat_progress_variants_during_cancel() {
    let health_snapshot = loading_health_snapshot();
    let cancelled_request = RequestId::new(134);

    // Positive & boundary: every chat progress event drains for the cancelled request.
    for progress_event in sample_chat_progress_events(cancelled_request) {
        assert!(is_progress_of_request(&progress_event, cancelled_request));
        assert!(!is_progress_of_request(
            &progress_event,
            RequestId::new(135)
        ));
        assert_drains(&health_snapshot, progress_event, cancelled_request, false);
    }

    // Negative: PromptPreparationProgress for another request or under stepped mode rejects.
    for (unexpected_event, expects_stepped_finalization) in [
        (
            prompt_preparation_progress_of(
                135,
                ipc_protocol::PromptPreparationStage::RestoringAstroSsdPromptCache,
            ),
            false,
        ),
        (
            prompt_preparation_progress_of(
                134,
                ipc_protocol::PromptPreparationStage::PreparingPrompt,
            ),
            true,
        ),
    ] {
        let cancellation_error = react_to_cancellation_event(
            &health_snapshot,
            unexpected_event,
            cancelled_request,
            expects_stepped_finalization,
        )
        .expect_err("mismatched or wrong-mode PromptPreparationProgress must reject");
        assert!(matches!(
            cancellation_error,
            crate::WorkerControlError::UnexpectedCancellationEvent {
                request_id: 134,
                ..
            }
        ));
    }
}

#[test]
fn should_reject_mismatched_requests_wrong_finalization_modes_and_control_events_during_cancel() {
    let invalid_cancellation_cases = [
        (first_decode_of(8), false),
        (training_progress_of(8), true),
        (training_progress_of(7), false),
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
        (
            WorkerEvent::MlxMemoryLimitChanged {
                effective_mlx_memory_ceiling_bytes: 32_212_254_720,
                minimum_mlx_memory_ceiling_bytes: 25_769_803_776,
                expert_memory_mode: ipc_protocol::ExpertMemoryMode::Resident,
                mlx_memory_snapshot: None,
                expert_residency: None,
            },
            false,
        ),
        (
            WorkerEvent::MlxMemoryLimitRejected {
                requested_mlx_memory_ceiling_bytes: 10_737_418_240,
                minimum_mlx_memory_ceiling_bytes: 25_769_803_776,
                machine_mlx_memory_ceiling_bytes: 51_539_607_552,
                reason: "below minimum".to_owned(),
            },
            false,
        ),
        (
            WorkerEvent::AstroSsdPromptCacheCleared {
                model_id: None,
                blocks_removed: 0,
                bytes_freed: 0,
            },
            false,
        ),
    ];

    for (unexpected_event, expects_stepped_finalization) in invalid_cancellation_cases {
        let cancellation_error = react_to_cancellation_event(
            &loading_health_snapshot(),
            unexpected_event,
            RequestId::new(7),
            expects_stepped_finalization,
        )
        .expect_err("mismatched, wrong-mode, or control-plane events must fail cancellation");
        assert!(matches!(
            cancellation_error,
            crate::WorkerControlError::UnexpectedCancellationEvent { request_id: 7, .. }
        ));
    }
}
