//! Unit contracts for process-scoped worker-event handling that touches
//! request-scoped state.

use std::sync::{Arc, RwLock};

use ipc_protocol::{RequestId, WorkerEvent, WorkerMlxMemorySnapshot, WorkerModelCapabilities};
use tokio::sync::mpsc;

use crate::worker::event_handler::{
    handle_worker_event, outside_astro_ssd_prompt_cache_clear_wait_violation,
    outside_model_swap_wait_violation,
};
use crate::worker::loop_types::{ActiveChatSlots, ActiveWorkerRequest};
use crate::worker::loop_types_tests::{test_active_generation, test_decode_memory_snapshot};
use crate::{
    CompletionAttributionLog, GenerationPerformanceLog, WorkerHealthSnapshot, WorkerHealthStatus,
};

fn standalone_sample(peak_memory_bytes: u64) -> WorkerMlxMemorySnapshot {
    test_decode_memory_snapshot(peak_memory_bytes)
}

fn active_chat_request(
    stream_event_sender: mpsc::Sender<crate::ChatGenerationStreamEvent>,
    maximum_output_tokens: u16,
) -> ActiveWorkerRequest {
    ActiveWorkerRequest::Chat(ActiveChatSlots::solo(test_active_generation(
        RequestId::new(1),
        stream_event_sender,
        maximum_output_tokens,
    )))
}

fn dispatch_with_state(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    is_ready: &mut bool,
    active_request: &mut Option<ActiveWorkerRequest>,
) -> Result<(), crate::WorkerControlError> {
    let performance_log_directory = tempfile::tempdir().expect("performance log directory");
    let mut performance_log =
        GenerationPerformanceLog::open(performance_log_directory.path()).expect("performance log");
    handle_worker_event(
        worker_event,
        health_snapshot,
        is_ready,
        &mut None,
        active_request,
        &mut performance_log,
        &mut CompletionAttributionLog::disabled(),
    )
}

fn dispatch_event(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_request: &mut Option<ActiveWorkerRequest>,
) -> Result<(), crate::WorkerControlError> {
    dispatch_with_state(worker_event, health_snapshot, &mut true, active_request)
}

fn violation_description(dispatch_outcome: Result<(), crate::WorkerControlError>) -> &'static str {
    match dispatch_outcome {
        Err(crate::WorkerControlError::WorkerProtocolViolation { description }) => description,
        other => panic!("expected a protocol violation, got {other:?}"),
    }
}

fn sample_chunk_report() -> ipc_protocol::NeuralEngineChunkReport {
    ipc_protocol::NeuralEngineChunkReport {
        placement: ipc_protocol::NeuralEngineChunkPlacement::BothEngines,
        chunk_token_count: 2_048,
        neural_engine_token_count: 512,
        elapsed_millis: 100,
        is_prompt_warm: false,
    }
}

fn text_output_event(request_id: RequestId, text: &str) -> WorkerEvent {
    WorkerEvent::Output {
        request_id,
        sequence_number: 0,
        generated_token_count: 1,
        outputs: vec![ipc_protocol::ChatGenerationOutput::Text {
            text: text.to_owned(),
        }],
        mlx_memory_snapshot: None,
        expert_residency: None,
    }
}

fn completed_event(
    request_id: RequestId,
    generated_token_count: u16,
    reason: ipc_protocol::ChatGenerationCompletionReason,
) -> WorkerEvent {
    WorkerEvent::Completed {
        request_id,
        prompt_token_count: 4,
        generated_token_count,
        reasoning_token_count: 0,
        astro_ssd_prompt_cache_restored_token_count: 0,
        astro_ssd_prompt_cache_diagnostics: None,
        reason,
    }
}

fn sample_neural_engine_vision_status() -> ipc_protocol::NeuralEngineVisionStatus {
    ipc_protocol::NeuralEngineVisionStatus::ready(
        27,
        "fp16",
        vec![256, 576, 1_024, 2_304, 4_096],
        893_142_496,
    )
}

#[test]
fn should_classify_unsolicited_health_publications_and_exclude_control_and_lifecycle_events() {
    let prompt_chunk = ipc_protocol::PromptProcessingChunkReport {
        chunk_tokens: 2_048,
        reason: ipc_protocol::PromptProcessingChunkReason::ModelWithoutExperts,
    };
    for health_event in [
        WorkerEvent::ExpertMemoryModeChanged {
            expert_memory_mode: ipc_protocol::ExpertMemoryMode::Resident,
        },
        WorkerEvent::NeuralEnginePrefillChanged {
            neural_engine_prefill: ipc_protocol::NeuralEnginePrefillStatus::Off,
        },
        WorkerEvent::NeuralEngineVisionChanged {
            neural_engine_vision: sample_neural_engine_vision_status(),
        },
        WorkerEvent::PromptProcessingChunkChanged {
            prompt_processing_chunk: prompt_chunk,
        },
        WorkerEvent::NeuralEngineChunkFinished {
            report: sample_chunk_report(),
        },
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: ipc_protocol::ModelLoadInFlight::unnamed(),
        },
        WorkerEvent::MlxMemorySample {
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        WorkerEvent::ParallelSlotsChanged {
            parallel_slots: ipc_protocol::ParallelSlotsStatus::solo(None, None),
        },
    ] {
        assert!(super::event_handler::is_health_publication_event(
            &health_event
        ));
    }

    for non_health_event in [
        WorkerEvent::MlxMemoryLimitChanged {
            effective_mlx_memory_ceiling_bytes: 32,
            minimum_mlx_memory_ceiling_bytes: 25,
            expert_memory_mode: ipc_protocol::ExpertMemoryMode::Resident,
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        WorkerEvent::MlxMemoryLimitRejected {
            requested_mlx_memory_ceiling_bytes: 10,
            minimum_mlx_memory_ceiling_bytes: 25,
            machine_mlx_memory_ceiling_bytes: 50,
            reason: "below minimum".to_owned(),
        },
        WorkerEvent::AstroSsdPromptCacheCleared {
            model_id: None,
            blocks_removed: 0,
            bytes_freed: 0,
        },
        WorkerEvent::GenerationFinalized {
            request_id: RequestId::new(1),
            expert_memory_mode: None,
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        WorkerEvent::FirstDecodeCompleted {
            request_id: RequestId::new(1),
            elapsed_millis: 1,
        },
    ] {
        assert!(!super::event_handler::is_health_publication_event(
            &non_health_event
        ));
    }
}

#[test]
fn should_report_outside_wait_protocol_violations_for_model_swap_and_prompt_cache_clear() {
    let swap_cases = [
        (
            WorkerEvent::ModelSwapped {
                model_id: String::from("qwen3.5"),
                capabilities: WorkerModelCapabilities::default(),
                expert_memory_mode: None,
                minimum_mlx_memory_ceiling_bytes: 0,
            },
            "model swap acknowledgement outside model swap wait",
        ),
        (
            WorkerEvent::ModelSwapFailed {
                loaded_model_remains_ready: false,
                model_load_failure_reason: String::from("load failed"),
            },
            "model swap failure outside model swap wait",
        ),
        (
            WorkerEvent::Idle {
                machine_mlx_memory_ceiling_bytes: 0,
                effective_mlx_memory_ceiling_bytes: 0,
                minimum_mlx_memory_ceiling_bytes: 0,
                wired_residency_budget_bytes: None,
            },
            "unexpected event in the model-swap wait violation",
        ),
    ];

    for (swap_event, expected_description) in swap_cases {
        assert_eq!(
            violation_description(Err(outside_model_swap_wait_violation(&swap_event))),
            expected_description
        );
    }

    let cache_clear_ack = WorkerEvent::AstroSsdPromptCacheCleared {
        model_id: None,
        blocks_removed: 0,
        bytes_freed: 0,
    };
    assert_eq!(
        violation_description(Err(outside_astro_ssd_prompt_cache_clear_wait_violation(
            &cache_clear_ack,
        ))),
        "astro-ssd-prompt-cache clear acknowledgement outside astro-ssd-prompt-cache clear wait"
    );
}

/// A load reports before readiness and clears the previous model's Neural Engine status.
#[test]
fn should_publish_load_in_flight_before_readiness_and_clear_previous_neural_engine_status() {
    let loading_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));
    let model_load_in_flight = ipc_protocol::ModelLoadInFlight::for_model("next-model");
    let mut is_ready = false;
    dispatch_with_state(
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: model_load_in_flight.clone(),
        },
        &loading_snapshot,
        &mut is_ready,
        &mut None,
    )
    .expect("load report is valid before readiness");
    assert!(!is_ready);
    assert_eq!(
        loading_snapshot.read().expect("reads").model_load_in_flight,
        Some(model_load_in_flight)
    );

    let ready_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    ready_snapshot
        .write()
        .expect("writes")
        .neural_engine_prefill = Some(ipc_protocol::NeuralEnginePrefillStatus::Off);
    dispatch_event(
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: ipc_protocol::ModelLoadInFlight::for_model("next-model"),
        },
        &ready_snapshot,
        &mut None,
    )
    .expect("load report clears prior prefill status");
    assert_eq!(
        ready_snapshot.read().expect("reads").neural_engine_prefill,
        None
    );
}

#[test]
fn should_publish_requestless_neural_engine_chunk_counts_and_memory_limit_rejections() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    dispatch_event(
        WorkerEvent::NeuralEngineChunkFinished {
            report: sample_chunk_report(),
        },
        &health_snapshot,
        &mut None,
    )
    .expect("chunk report belongs to no request");

    dispatch_event(
        WorkerEvent::MlxMemoryLimitRejected {
            requested_mlx_memory_ceiling_bytes: 1_000,
            minimum_mlx_memory_ceiling_bytes: 4_000,
            machine_mlx_memory_ceiling_bytes: 64_000,
            reason: "the limit is below the model's core weights".to_owned(),
        },
        &health_snapshot,
        &mut None,
    )
    .expect("limit rejection belongs to no request");

    let published = health_snapshot.read().expect("reads");
    assert_eq!(
        published.serving_session.neural_engine.prompt_token_count,
        2_048
    );
    assert_eq!(published.minimum_mlx_memory_ceiling_bytes, 4_000);
    assert_eq!(
        published.mlx_memory_limit_error.as_deref(),
        Some("the limit is below the model's core weights")
    );
}

#[test]
fn should_fold_standalone_and_finalized_mlx_memory_snapshots_into_active_chat_request() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_request = Some(active_chat_request(stream_event_sender, 200));

    dispatch_event(
        WorkerEvent::MlxMemorySample {
            mlx_memory_snapshot: Some(standalone_sample(37_398_417_028)),
            expert_residency: None,
        },
        &health_snapshot,
        &mut active_request,
    )
    .expect("standalone sample event should fold peak memory");
    let Some(ActiveWorkerRequest::Chat(ref chat_slots)) = active_request else {
        panic!("chat request must remain active");
    };
    assert_eq!(
        chat_slots
            .first()
            .expect("slot 0")
            .maximum_mlx_peak_memory_bytes,
        Some(37_398_417_028)
    );

    dispatch_event(
        WorkerEvent::GenerationFinalized {
            request_id: RequestId::new(1),
            expert_memory_mode: None,
            mlx_memory_snapshot: Some(standalone_sample(40_000_000_000)),
            expert_residency: None,
        },
        &health_snapshot,
        &mut active_request,
    )
    .expect("finalized state of active request should fold peak and active memory");
    let Some(ActiveWorkerRequest::Chat(chat_slots)) = active_request else {
        panic!("chat request must remain active until completion");
    };
    let chat_request = chat_slots.first().expect("slot 0");
    assert_eq!(
        chat_request.maximum_mlx_peak_memory_bytes,
        Some(40_000_000_000)
    );
    assert_eq!(
        chat_request.last_mlx_active_memory_bytes,
        Some(20_000_000_000)
    );
}

#[test]
fn should_reject_mismatched_finalization_and_orphan_chat_events() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_request = Some(active_chat_request(stream_event_sender, 200));

    let mismatched_finalization = dispatch_event(
        WorkerEvent::GenerationFinalized {
            request_id: RequestId::new(2),
            expert_memory_mode: None,
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        &health_snapshot,
        &mut active_request,
    );
    assert_eq!(
        violation_description(mismatched_finalization),
        "finalized generation state request mismatch"
    );

    let orphan_output = dispatch_event(
        WorkerEvent::Output {
            request_id: RequestId::new(1),
            sequence_number: 0,
            generated_token_count: 1,
            outputs: Vec::new(),
            mlx_memory_snapshot: None,
            expert_residency: None,
        },
        &health_snapshot,
        &mut None,
    );
    assert_eq!(
        violation_description(orphan_output),
        "chat event without an active chat request"
    );

    let orphan_failure = dispatch_event(
        WorkerEvent::Failed {
            request_id: RequestId::new(1),
            reason: ipc_protocol::ChatGenerationFailureReason::OutOfGraphicsMemory,
        },
        &health_snapshot,
        &mut None,
    );
    assert_eq!(
        violation_description(orphan_failure),
        "failure without an active request"
    );
}

#[test]
fn should_route_interleaved_and_cancelled_multi_slot_chat_events_without_disrupting_siblings() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    let (sender_one, mut receiver_one) = mpsc::channel(16);
    let (sender_two, mut receiver_two) = mpsc::channel(16);
    let mut interleaved_slots =
        ActiveChatSlots::solo(test_active_generation(RequestId::new(10), sender_one, 64));
    interleaved_slots.push(test_active_generation(RequestId::new(20), sender_two, 64));
    let mut active_request = Some(ActiveWorkerRequest::Chat(interleaved_slots));

    dispatch_event(
        text_output_event(RequestId::new(20), "two"),
        &health_snapshot,
        &mut active_request,
    )
    .expect("slot 20 output routes cleanly");
    dispatch_event(
        completed_event(
            RequestId::new(20),
            1,
            ipc_protocol::ChatGenerationCompletionReason::EndOfSequence,
        ),
        &health_snapshot,
        &mut active_request,
    )
    .expect("slot 20 completion leaves slot 10 active");
    assert!(active_request.is_some());
    assert_eq!(
        receiver_two.try_recv().ok(),
        Some(crate::ChatGenerationStreamEvent::TextFragment(
            "two".to_owned()
        ))
    );
    assert!(receiver_one.try_recv().is_err());

    let (cancel_sender, _cancel_receiver) = mpsc::channel(16);
    let (alive_sender, mut alive_receiver) = mpsc::channel(16);
    let mut cancelling_slot = test_active_generation(RequestId::new(11), cancel_sender, 64);
    cancelling_slot.is_cancelling = true;
    let mut mixed_slots = ActiveChatSlots::solo(cancelling_slot);
    mixed_slots.push(test_active_generation(RequestId::new(22), alive_sender, 64));
    let mut mixed_request = Some(ActiveWorkerRequest::Chat(mixed_slots));

    dispatch_event(
        completed_event(
            RequestId::new(11),
            0,
            ipc_protocol::ChatGenerationCompletionReason::Cancelled,
        ),
        &health_snapshot,
        &mut mixed_request,
    )
    .expect("cancelled sibling completion is absorbed");
    dispatch_event(
        text_output_event(RequestId::new(22), "still alive"),
        &health_snapshot,
        &mut mixed_request,
    )
    .expect("remaining sibling keeps streaming");
    assert_eq!(
        alive_receiver.try_recv().ok(),
        Some(crate::ChatGenerationStreamEvent::TextFragment(
            "still alive".to_owned()
        ))
    );
}
