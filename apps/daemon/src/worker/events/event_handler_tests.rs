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

#[test]
fn should_fold_a_standalone_memory_sample_peak_into_the_active_chat_request() {
    let temporary_log_directory = tempfile::tempdir().expect("temporary log directory");
    let mut performance_log =
        GenerationPerformanceLog::open(temporary_log_directory.path()).expect("performance log");
    let mut completion_log = CompletionAttributionLog::disabled();
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_request = Some(active_chat_request(stream_event_sender, 200));
    let sample_event = WorkerEvent::MlxMemorySample {
        mlx_memory_snapshot: Some(standalone_sample(37_398_417_028)),
        expert_residency: None,
    };

    handle_worker_event(
        sample_event,
        &health_snapshot,
        &mut true,
        &mut None,
        &mut active_request,
        &mut performance_log,
        &mut completion_log,
    )
    .expect("the standalone sample event should be accepted");

    let folded_peak = match active_request {
        Some(ActiveWorkerRequest::Chat(chat_slots)) => chat_slots
            .first()
            .and_then(|chat_request| chat_request.maximum_mlx_peak_memory_bytes),
        _ => panic!("the chat request should remain active"),
    };
    assert_eq!(folded_peak, Some(37_398_417_028));
}

#[test]
fn should_report_the_acknowledgement_violation_for_a_model_swap_outside_wait() {
    let model_swap_acknowledgement = WorkerEvent::ModelSwapped {
        model_id: String::from("qwen3.5"),
        capabilities: WorkerModelCapabilities::default(),
        expert_memory_mode: None,
        minimum_mlx_memory_ceiling_bytes: 0,
    };
    let violation = outside_model_swap_wait_violation(&model_swap_acknowledgement);
    assert!(
        matches!(
            violation,
            crate::WorkerControlError::WorkerProtocolViolation { description }
                if description == "model swap acknowledgement outside model swap wait"
        ),
        "a swap acknowledgement outside swap wait carries its own message"
    );
}

#[test]
fn should_report_the_failure_violation_for_a_model_swap_failure_outside_wait() {
    let model_swap_failure = WorkerEvent::ModelSwapFailed {
        loaded_model_remains_ready: false,
        model_load_failure_reason: String::from("load failed"),
    };
    let violation = outside_model_swap_wait_violation(&model_swap_failure);
    assert!(
        matches!(
            violation,
            crate::WorkerControlError::WorkerProtocolViolation { description }
                if description == "model swap failure outside model swap wait"
        ),
        "a swap failure outside swap wait carries its own message"
    );
}

#[test]
fn should_report_a_fallback_violation_for_an_unrouted_event() {
    let violation = outside_model_swap_wait_violation(&WorkerEvent::Idle {
        machine_mlx_memory_ceiling_bytes: 0,
        effective_mlx_memory_ceiling_bytes: 0,
        minimum_mlx_memory_ceiling_bytes: 0,
        wired_residency_budget_bytes: None,
    });
    assert!(
        matches!(
            violation,
            crate::WorkerControlError::WorkerProtocolViolation { description }
                if description == "unexpected event in the model-swap wait violation"
        ),
        "an event that never routes here still reports a violation, never a panic"
    );
}

#[test]
fn should_report_the_violation_for_an_astro_ssd_prompt_cache_clear_acknowledgement_outside_wait() {
    let astro_ssd_prompt_cache_clear_acknowledgement = WorkerEvent::AstroSsdPromptCacheCleared {
        model_id: None,
        blocks_removed: 0,
        bytes_freed: 0,
    };
    let violation = outside_astro_ssd_prompt_cache_clear_wait_violation(
        &astro_ssd_prompt_cache_clear_acknowledgement,
    );
    assert!(
        matches!(
            violation,
            crate::WorkerControlError::WorkerProtocolViolation { description }
                if description == "astro-ssd-prompt-cache clear acknowledgement outside astro-ssd-prompt-cache clear wait"
        ),
        "an astro-ssd-prompt-cache clear acknowledgement outside its clear wait carries its own message"
    );
}

/// A load reports before readiness and with no request active, so neither may read
/// as a protocol violation.
#[test]
fn should_publish_a_load_in_flight_with_no_request_active() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));
    let model_load_in_flight = ipc_protocol::ModelLoadInFlight::for_model("next-model");
    let mut is_ready = false;
    let mut model_load_deadline = None;
    let mut active_request = None;
    let temporary_log_directory = tempfile::tempdir().expect("temporary log directory");
    let mut performance_log =
        GenerationPerformanceLog::open(temporary_log_directory.path()).expect("performance log");

    handle_worker_event(
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: model_load_in_flight.clone(),
        },
        &health_snapshot,
        &mut is_ready,
        &mut model_load_deadline,
        &mut active_request,
        &mut performance_log,
        &mut CompletionAttributionLog::disabled(),
    )
    .expect("a load report is valid before readiness");

    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot reads")
            .model_load_in_flight,
        Some(model_load_in_flight)
    );
    assert!(!is_ready, "a load report must not read as readiness");
}

/// The worker drops the previous model before it announces the next, so its programs
/// must not keep being described during the load.
#[test]
fn should_forget_the_previous_models_neural_engine_status_when_a_load_starts() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    health_snapshot
        .write()
        .expect("the snapshot writes")
        .neural_engine_prefill = Some(ipc_protocol::NeuralEnginePrefillStatus::Off);
    let mut is_ready = true;
    let mut model_load_deadline = None;
    let mut active_request = None;
    let temporary_log_directory = tempfile::tempdir().expect("temporary log directory");
    let mut performance_log =
        GenerationPerformanceLog::open(temporary_log_directory.path()).expect("performance log");

    handle_worker_event(
        WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: ipc_protocol::ModelLoadInFlight::for_model("next-model"),
        },
        &health_snapshot,
        &mut is_ready,
        &mut model_load_deadline,
        &mut active_request,
        &mut performance_log,
        &mut CompletionAttributionLog::disabled(),
    )
    .expect("a load report is valid at any idle moment");

    assert_eq!(
        health_snapshot
            .read()
            .expect("the snapshot reads")
            .neural_engine_prefill,
        None
    );
}

#[test]
fn should_count_a_neural_engine_chunk_with_no_request_active() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        WorkerHealthStatus::Loading,
    )));
    let mut active_request = None;
    let temporary_log_directory = tempfile::tempdir().expect("a temporary directory");
    let mut performance_log =
        GenerationPerformanceLog::open(temporary_log_directory.path()).expect("performance log");

    handle_worker_event(
        WorkerEvent::NeuralEngineChunkFinished {
            report: ipc_protocol::NeuralEngineChunkReport {
                placement: ipc_protocol::NeuralEngineChunkPlacement::GpuWakingPrograms,
                chunk_token_count: 2_048,
                neural_engine_token_count: 0,
                elapsed_millis: 350,
                is_prompt_warm: false,
            },
        },
        &health_snapshot,
        &mut true,
        &mut None,
        &mut active_request,
        &mut performance_log,
        &mut CompletionAttributionLog::disabled(),
    )
    .expect("a chunk report belongs to no request");

    let totals = health_snapshot
        .read()
        .expect("the snapshot reads")
        .serving_session
        .neural_engine
        .clone();
    assert_eq!(totals.prompt_token_count, 2_048);
    assert_eq!(totals.neural_engine_token_count, 0);
}

/// Runs one event through the dispatch with no readiness, no deadline and
/// the given active request, the way the worker loop does.
fn dispatch_event(
    worker_event: WorkerEvent,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_request: &mut Option<ActiveWorkerRequest>,
) -> Result<(), crate::WorkerControlError> {
    let performance_log_directory = tempfile::tempdir().expect("performance log directory");
    let mut performance_log =
        GenerationPerformanceLog::open(performance_log_directory.path()).expect("performance log");
    handle_worker_event(
        worker_event,
        health_snapshot,
        &mut true,
        &mut None,
        active_request,
        &mut performance_log,
        &mut CompletionAttributionLog::disabled(),
    )
}

fn violation_description(dispatch_outcome: Result<(), crate::WorkerControlError>) -> &'static str {
    match dispatch_outcome {
        Err(crate::WorkerControlError::WorkerProtocolViolation { description }) => description,
        other => panic!("expected a protocol violation, got {other:?}"),
    }
}

#[test]
fn should_publish_a_memory_limit_rejection_without_any_request_active() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));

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
    .expect("a limit rejection belongs to no request");

    let published_snapshot = health_snapshot.read().expect("the snapshot reads");
    assert_eq!(published_snapshot.minimum_mlx_memory_ceiling_bytes, 4_000);
    assert_eq!(
        published_snapshot.mlx_memory_limit_error.as_deref(),
        Some("the limit is below the model's core weights")
    );
}

#[test]
fn should_fold_a_finalized_generations_memory_into_the_matching_chat_request() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_request = Some(active_chat_request(stream_event_sender, 200));

    dispatch_event(
        WorkerEvent::GenerationFinalized {
            request_id: RequestId::new(1),
            expert_memory_mode: None,
            mlx_memory_snapshot: Some(standalone_sample(40_000)),
            expert_residency: None,
        },
        &health_snapshot,
        &mut active_request,
    )
    .expect("the finalized state of the active request should be accepted");

    let Some(ActiveWorkerRequest::Chat(chat_slots)) = active_request else {
        panic!("the chat request should remain active until its completion");
    };
    let chat_request = chat_slots.first().expect("slot 0 must exist");
    assert_eq!(chat_request.maximum_mlx_peak_memory_bytes, Some(40_000));
    assert_eq!(chat_request.last_mlx_active_memory_bytes, Some(20_000));
}

#[test]
fn should_refuse_a_finalized_generation_that_belongs_to_another_request() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_request = Some(active_chat_request(stream_event_sender, 200));

    let dispatch_outcome = dispatch_event(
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
        violation_description(dispatch_outcome),
        "finalized generation state request mismatch"
    );
}

#[test]
fn should_refuse_chat_output_when_no_chat_request_is_active() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));

    let dispatch_outcome = dispatch_event(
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
        violation_description(dispatch_outcome),
        "chat event without an active chat request"
    );
}

#[test]
fn should_refuse_a_chat_failure_when_no_request_is_active() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));

    let dispatch_outcome = dispatch_event(
        WorkerEvent::Failed {
            request_id: RequestId::new(1),
            reason: ipc_protocol::ChatGenerationFailureReason::OutOfGraphicsMemory,
        },
        &health_snapshot,
        &mut None,
    );

    assert_eq!(
        violation_description(dispatch_outcome),
        "failure without an active request"
    );
}

#[test]
fn should_classify_unsolicited_health_publications_and_exclude_control_and_lifecycle_events() {
    let health_events = [
        WorkerEvent::ExpertMemoryModeChanged {
            expert_memory_mode: ipc_protocol::ExpertMemoryMode::Resident,
        },
        WorkerEvent::NeuralEnginePrefillChanged {
            neural_engine_prefill: ipc_protocol::NeuralEnginePrefillStatus::Off,
        },
        WorkerEvent::PromptProcessingChunkChanged {
            prompt_processing_chunk: ipc_protocol::PromptProcessingChunkReport {
                chunk_tokens: 2_048,
                reason: ipc_protocol::PromptProcessingChunkReason::ModelWithoutExperts,
            },
        },
        WorkerEvent::NeuralEngineChunkFinished {
            report: ipc_protocol::NeuralEngineChunkReport {
                placement: ipc_protocol::NeuralEngineChunkPlacement::BothEngines,
                chunk_token_count: 1_024,
                neural_engine_token_count: 512,
                elapsed_millis: 100,
                is_prompt_warm: false,
            },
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
    ];
    for health_event in health_events {
        assert!(super::event_handler::is_health_publication_event(
            &health_event
        ));
    }

    let non_health_events = [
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
    ];
    for non_health_event in non_health_events {
        assert!(!super::event_handler::is_health_publication_event(
            &non_health_event
        ));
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

#[test]
fn should_route_interleaved_multi_slot_outputs_and_preserve_sibling_on_completion() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    let (sender_one, mut receiver_one) = mpsc::channel(16);
    let (sender_two, mut receiver_two) = mpsc::channel(16);
    let mut slots =
        ActiveChatSlots::solo(test_active_generation(RequestId::new(10), sender_one, 64));
    slots.push(test_active_generation(RequestId::new(20), sender_two, 64));
    let mut active_request = Some(ActiveWorkerRequest::Chat(slots));

    dispatch_event(
        text_output_event(RequestId::new(20), "two"),
        &health_snapshot,
        &mut active_request,
    )
    .expect("slot 20 output should route cleanly");
    dispatch_event(
        completed_event(
            RequestId::new(20),
            1,
            ipc_protocol::ChatGenerationCompletionReason::EndOfSequence,
        ),
        &health_snapshot,
        &mut active_request,
    )
    .expect("slot 20 completion should leave slot 10 active");

    assert!(active_request.is_some(), "slot 10 must stay active");
    assert_eq!(
        receiver_two.try_recv().ok(),
        Some(crate::ChatGenerationStreamEvent::TextFragment(
            "two".to_owned()
        ))
    );
    assert!(
        receiver_one.try_recv().is_err(),
        "slot 10 got no stray output"
    );
}

#[test]
fn should_absorb_cancelled_multi_slot_events_without_interrupting_sibling() {
    let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::ready_without_model(1)));
    let (sender_one, _receiver_one) = mpsc::channel(16);
    let (sender_two, mut receiver_two) = mpsc::channel(16);
    let mut cancelling_slot = test_active_generation(RequestId::new(11), sender_one, 64);
    cancelling_slot.is_cancelling = true;
    let mut slots = ActiveChatSlots::solo(cancelling_slot);
    slots.push(test_active_generation(RequestId::new(22), sender_two, 64));
    let mut active_request = Some(ActiveWorkerRequest::Chat(slots));

    dispatch_event(
        completed_event(
            RequestId::new(11),
            0,
            ipc_protocol::ChatGenerationCompletionReason::Cancelled,
        ),
        &health_snapshot,
        &mut active_request,
    )
    .expect("cancelled sibling completion must be absorbed cleanly");
    dispatch_event(
        text_output_event(RequestId::new(22), "still alive"),
        &health_snapshot,
        &mut active_request,
    )
    .expect("remaining sibling must keep streaming");

    assert_eq!(
        receiver_two.try_recv().ok(),
        Some(crate::ChatGenerationStreamEvent::TextFragment(
            "still alive".to_owned()
        ))
    );
}
