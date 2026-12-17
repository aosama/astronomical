//! Unit tests for the pure error-combination and candidate-event deferral helpers of worker replacement.

use super::combine_publication_errors;
use crate::WorkerControlError;

#[test]
fn should_wrap_publish_error_with_its_failed_cleanup_error() {
    let contained_error = combine_publication_errors(
        WorkerControlError::CandidateConfigurationGenerationMismatch,
        Some(WorkerControlError::GenerationBusy),
    );

    match contained_error {
        WorkerControlError::OperationAndCleanupFailed { operation, cleanup } => {
            assert!(matches!(
                *operation,
                WorkerControlError::CandidateConfigurationGenerationMismatch
            ));
            assert!(matches!(*cleanup, WorkerControlError::GenerationBusy));
        }
        unexpected_error => panic!("unexpected contained error: {unexpected_error}"),
    }
}

#[test]
fn should_keep_publish_error_unchanged_when_cleanup_succeeded() {
    let contained_error = combine_publication_errors(
        WorkerControlError::CandidateConfigurationGenerationMismatch,
        None,
    );

    assert!(matches!(
        contained_error,
        WorkerControlError::CandidateConfigurationGenerationMismatch
    ));
}

#[test]
fn should_nest_an_already_combined_publish_error_inside_the_cleanup_wrapper() {
    let contained_error = combine_publication_errors(
        WorkerControlError::OperationAndCleanupFailed {
            operation: Box::new(WorkerControlError::CandidateConfigurationGenerationMismatch),
            cleanup: Box::new(WorkerControlError::GenerationBusy),
        },
        Some(WorkerControlError::MissingActiveWorker),
    );

    match contained_error {
        WorkerControlError::OperationAndCleanupFailed { operation, cleanup } => {
            assert!(matches!(
                *operation,
                WorkerControlError::OperationAndCleanupFailed { .. }
            ));
            assert!(matches!(*cleanup, WorkerControlError::MissingActiveWorker));
        }
        unexpected_error => panic!("unexpected contained error: {unexpected_error}"),
    }
}

#[test]
fn should_defer_health_publication_events_and_drop_load_in_flight_for_candidate() {
    let mut deferred_events = Vec::new();
    let chunk_event = ipc_protocol::WorkerEvent::PromptProcessingChunkChanged {
        prompt_processing_chunk: ipc_protocol::PromptProcessingChunkReport {
            chunk_tokens: 2_048,
            reason: ipc_protocol::PromptProcessingChunkReason::ModelWithoutExperts,
        },
    };
    super::defer_or_reject_candidate_event(chunk_event.clone(), &mut deferred_events)
        .expect("PromptProcessingChunkChanged should be deferred until candidate is ready");
    assert_eq!(deferred_events, vec![chunk_event]);

    super::defer_or_reject_candidate_event(
        ipc_protocol::WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: ipc_protocol::ModelLoadInFlight::unnamed(),
        },
        &mut deferred_events,
    )
    .expect("ModelLoadInFlight should be dropped rather than replayed after Ready");
    assert_eq!(deferred_events.len(), 1);
}

#[test]
fn should_reject_unexpected_candidate_events_and_excess_deferred_events() {
    let mut deferred_events = Vec::new();
    let unexpected_error = super::defer_or_reject_candidate_event(
        ipc_protocol::WorkerEvent::AstroSsdPromptCacheCleared {
            model_id: None,
            blocks_removed: 0,
            bytes_freed: 0,
        },
        &mut deferred_events,
    )
    .expect_err("waited-for events must be rejected during candidate startup");
    assert!(matches!(
        unexpected_error,
        WorkerControlError::UnexpectedCandidateEvent { .. }
    ));

    let sample_event = ipc_protocol::WorkerEvent::MlxMemorySample {
        mlx_memory_snapshot: None,
        expert_residency: None,
    };
    let mut full_deferred_events =
        vec![sample_event.clone(); super::MAXIMUM_DEFERRED_CANDIDATE_PROCESS_EVENTS - 1];
    super::defer_or_reject_candidate_event(sample_event.clone(), &mut full_deferred_events)
        .expect("reaching the exact deferred event cap should be accepted");
    assert_eq!(
        full_deferred_events.len(),
        super::MAXIMUM_DEFERRED_CANDIDATE_PROCESS_EVENTS
    );
    super::defer_or_reject_candidate_event(
        ipc_protocol::WorkerEvent::ModelLoadInFlight {
            model_load_in_flight: ipc_protocol::ModelLoadInFlight::unnamed(),
        },
        &mut full_deferred_events,
    )
    .expect("ModelLoadInFlight should be dropped even when the deferred queue is full");
    let overflow_error =
        super::defer_or_reject_candidate_event(sample_event, &mut full_deferred_events)
            .expect_err("exceeding the deferred process event cap must fail candidate startup");
    assert!(matches!(
        overflow_error,
        WorkerControlError::CandidateProtocolViolation { .. }
    ));
}
