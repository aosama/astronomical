use std::sync::{Arc, RwLock};
use std::time::Duration;

use ipc_protocol::{
    ExpertMemoryMode, RequestId, WorkerEvent, WorkerExpertResidencySnapshot,
    WorkerMlxMemorySnapshot, WorkerRuntimeFeatureConfiguration,
};
use tokio::time::{Instant, timeout, timeout_at};

use crate::serving::chat_generation_executor;
use crate::worker::event_handler::{
    HealthEventDispatch, HealthPublicationRequestContext, is_health_publication_event,
    try_apply_health_publication_event,
};
use crate::worker::health::{
    clear_active_request_progress, clear_latest_mlx_memory_snapshot, publish_activity,
    publish_expert_memory_mode, publish_health, publish_latest_mlx_memory_snapshot,
    publish_model_load_in_flight,
};
use crate::worker::loop_types::ActiveWorkerRequest;
use crate::worker::process::load_deadline::ModelLoadBudget;
use crate::{
    ChatGenerationStreamErrorCode, ChatGenerationStreamEvent, WorkerActivity, WorkerControlError,
    WorkerHealthSnapshot, WorkerHealthStatus, WorkerProcess, WorkerTerminationOutcome,
};

pub(in crate::worker) async fn cancel_active_generation(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_request: &mut Option<ActiveWorkerRequest>,
    cancellation_acknowledgement_timeout: Duration,
    recovery_acknowledgement_timeout: Duration,
    is_ready: &mut bool,
) {
    let Some(cancelled_request) = active_request.take() else {
        return;
    };
    publish_activity(health_snapshot, WorkerActivity::Idle);
    clear_active_request_progress(health_snapshot);
    let cancellation_outcome = cancel_worker_requests(
        worker_process,
        health_snapshot,
        cancelled_request.request_ids(),
        cancellation_acknowledgement_timeout,
        matches!(
            cancelled_request,
            ActiveWorkerRequest::Image(_)
                | ActiveWorkerRequest::Speech(_)
                | ActiveWorkerRequest::Decisions(_)
                | ActiveWorkerRequest::Embeddings(_)
                | ActiveWorkerRequest::Transcription(_)
        ),
    )
    .await;
    if let Err(cancellation_error) = cancellation_outcome {
        tracing::error!(error = %cancellation_error, "worker cancellation failed; replacing worker");
        *is_ready = false;
        publish_health(
            health_snapshot,
            WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Loading),
        );
        if let Err(cleanup_error) = worker_process.force_terminate().await {
            tracing::error!(error = %cleanup_error, "failed to terminate worker after cancellation failure");
            publish_health(
                health_snapshot,
                WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
            );
            return;
        }
        if let Err(recovery_error) = replace_terminated_worker(
            worker_process,
            health_snapshot,
            recovery_acknowledgement_timeout,
        )
        .await
        {
            tracing::error!(error = %recovery_error, "failed to replace worker after cancellation containment");
            return;
        }
        *is_ready = true;
    }
}

/// Relaunches an already-terminated worker from its trusted launch inputs and
/// waits for its startup acknowledgement. On failure the half-started
/// replacement is terminated and health is `Unavailable`, so callers only log.
///
/// Both the cancellation failure and failure containment recover through this
/// one path, so a replacement worker is validated the same way whichever
/// failure produced it.
pub(in crate::worker) async fn replace_terminated_worker(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    recovery_acknowledgement_timeout: Duration,
) -> Result<(), WorkerControlError> {
    let recovery_outcome = relaunch_and_acknowledge_worker(
        worker_process,
        health_snapshot,
        recovery_acknowledgement_timeout,
    )
    .await;
    if recovery_outcome.is_err() {
        let _cleanup_outcome = worker_process.force_terminate().await;
        publish_health(
            health_snapshot,
            WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
        );
    }
    recovery_outcome
}

async fn relaunch_and_acknowledge_worker(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    recovery_acknowledgement_timeout: Duration,
) -> Result<(), WorkerControlError> {
    worker_process.relaunch_after_termination().await?;
    let expected_configuration_generation = worker_process
        .expected_configuration_generation()
        .map(str::to_owned);
    let mut model_load_budget =
        ModelLoadBudget::start(Instant::now(), recovery_acknowledgement_timeout);
    let (readiness_event, runtime_configuration) = read_recovery_acknowledgement(
        worker_process,
        health_snapshot,
        expected_configuration_generation.as_deref(),
        &mut model_load_budget,
    )
    .await?;
    publish_recovery_acknowledgement(health_snapshot, readiness_event, runtime_configuration)
}

/// Nothing else is serving during a recovery, so this load is the one a waiting caller
/// wants to hear about. Both ways out of recovery replace the whole health snapshot,
/// which clears the report.
async fn next_event_publishing_load_progress(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    model_load_budget: &mut ModelLoadBudget,
) -> Result<Option<WorkerEvent>, WorkerControlError> {
    loop {
        let next_event_result = timeout_at(
            model_load_budget.next_deadline(),
            worker_process.next_event(),
        )
        .await;
        let worker_event = match next_event_result {
            Ok(read_outcome) => read_outcome?,
            Err(_deadline_elapsed) => {
                return Err(WorkerControlError::CandidateAcknowledgementTimeout {
                    acknowledgement_timeout_millis: model_load_budget.effective_timeout_millis(),
                });
            }
        };
        match worker_event {
            Some(WorkerEvent::ModelLoadInFlight {
                model_load_in_flight,
            }) => {
                model_load_budget
                    .observe_model_load_in_flight(Instant::now(), &model_load_in_flight);
                publish_model_load_in_flight(health_snapshot, Some(model_load_in_flight));
            }
            other_event => return Ok(other_event),
        }
    }
}

async fn read_recovery_acknowledgement(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    expected_configuration_generation: Option<&str>,
    model_load_budget: &mut ModelLoadBudget,
) -> Result<(WorkerEvent, Option<WorkerRuntimeFeatureConfiguration>), WorkerControlError> {
    let mut readiness_event = None;
    let mut runtime_configuration = None;
    loop {
        let worker_event =
            next_event_publishing_load_progress(worker_process, health_snapshot, model_load_budget)
                .await?
                .ok_or(WorkerControlError::WorkerEventStreamClosed)?;
        match worker_event {
            event @ (WorkerEvent::Idle { .. } | WorkerEvent::Ready { .. }) => {
                if readiness_event.replace(event).is_some() {
                    return Err(WorkerControlError::WorkerProtocolViolation {
                        description: "replacement worker emitted duplicate readiness",
                    });
                }
            }
            WorkerEvent::RuntimeFeatureConfigurationApplied {
                worker_runtime_feature_configuration,
            } => {
                if expected_configuration_generation
                    != Some(
                        worker_runtime_feature_configuration
                            .configuration_generation
                            .as_str(),
                    )
                {
                    return Err(WorkerControlError::WorkerProtocolViolation {
                        description: "replacement worker runtime configuration mismatch",
                    });
                }
                if runtime_configuration
                    .replace(worker_runtime_feature_configuration)
                    .is_some()
                {
                    return Err(WorkerControlError::WorkerProtocolViolation {
                        description: "replacement worker emitted duplicate runtime configuration",
                    });
                }
            }
            recovery_event => {
                validate_non_handshake_recovery_event(&recovery_event)?;
            }
        }
        if let Some(readiness_event) = readiness_event.clone()
            && (expected_configuration_generation.is_none() || runtime_configuration.is_some())
        {
            return Ok((readiness_event, runtime_configuration));
        }
    }
}

/// Validates a non-readiness, non-configuration event arriving during recovery
/// startup. Unsolicited health/telemetry events are intentionally discarded
/// because `publish_recovery_acknowledgement` replaces `health_snapshot`
/// wholesale once readiness completes (`ModelLoadInFlight` is already published
/// by `next_event_publishing_load_progress`).
fn validate_non_handshake_recovery_event(
    recovery_event: &WorkerEvent,
) -> Result<(), WorkerControlError> {
    if is_health_publication_event(recovery_event) {
        return Ok(());
    }
    Err(WorkerControlError::WorkerProtocolViolation {
        description: "replacement worker emitted an unexpected startup event",
    })
}

fn publish_recovery_acknowledgement(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    readiness_event: WorkerEvent,
    runtime_configuration: Option<WorkerRuntimeFeatureConfiguration>,
) -> Result<(), WorkerControlError> {
    match (&readiness_event, runtime_configuration.as_ref()) {
        (WorkerEvent::Idle { .. }, Some(configuration)) if configuration.loaded_model.is_some() => {
            return Err(WorkerControlError::WorkerProtocolViolation {
                description: "idle replacement worker acknowledged a loaded model",
            });
        }
        (WorkerEvent::Ready { model_id, .. }, Some(configuration))
            if configuration
                .loaded_model
                .as_ref()
                .map(|loaded_model| loaded_model.model_id())
                != Some(model_id.as_str()) =>
        {
            return Err(WorkerControlError::WorkerProtocolViolation {
                description: "ready replacement worker policy did not match its model",
            });
        }
        _ => {}
    }
    let mut recovered_snapshot = match readiness_event {
        WorkerEvent::Idle {
            machine_mlx_memory_ceiling_bytes,
            effective_mlx_memory_ceiling_bytes,
            minimum_mlx_memory_ceiling_bytes,
            wired_residency_budget_bytes,
        } => WorkerHealthSnapshot::ready_without_model_with_memory_limits(
            machine_mlx_memory_ceiling_bytes,
            effective_mlx_memory_ceiling_bytes,
            minimum_mlx_memory_ceiling_bytes,
            wired_residency_budget_bytes,
        ),
        WorkerEvent::Ready {
            model_id,
            capabilities,
        } => WorkerHealthSnapshot::ready_with_model(model_id, capabilities),
        _ => {
            return Err(WorkerControlError::WorkerProtocolViolation {
                description: "replacement worker acknowledgement lost readiness",
            });
        }
    };
    recovered_snapshot.worker_runtime_feature_configuration = runtime_configuration;
    publish_health(health_snapshot, recovered_snapshot);
    Ok(())
}

async fn cancel_worker_requests(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    mut pending_request_ids: Vec<RequestId>,
    cancellation_acknowledgement_timeout: Duration,
    expects_stepped_finalization: bool,
) -> Result<(), WorkerControlError> {
    for request_id in &pending_request_ids {
        worker_process.cancel_generation(*request_id).await?;
    }
    timeout(cancellation_acknowledgement_timeout, async {
        while !pending_request_ids.is_empty() {
            let worker_event = worker_process
                .next_event()
                .await?
                .ok_or(WorkerControlError::WorkerEventStreamClosed)?;
            let target_request_id = cancellation_event_target_request_id(&worker_event)
                .filter(|event_id| pending_request_ids.contains(event_id))
                .unwrap_or(pending_request_ids[0]);
            if matches!(
                react_to_cancellation_event(
                    health_snapshot,
                    worker_event,
                    target_request_id,
                    expects_stepped_finalization,
                )?,
                CancellationEventReaction::Acknowledged
            ) {
                pending_request_ids.retain(|id| *id != target_request_id);
            }
        }
        Ok(())
    })
    .await
    .map_err(|_| WorkerControlError::CancellationAckTimeout {
        cancellation_timeout_millis: cancellation_acknowledgement_timeout.as_millis(),
    })?
}

fn cancellation_event_target_request_id(worker_event: &WorkerEvent) -> Option<RequestId> {
    crate::worker::chat_event_handler::chat_generation_event_request_id(worker_event)
        .or_else(|| stepped_event_request_id(worker_event))
}

/// What the cancellation drain does with one worker event: keep waiting for
/// the acknowledgement, or stop because it arrived.
#[derive(Debug)]
enum CancellationEventReaction {
    KeepDraining,
    Acknowledged,
}

/// Publishes the memory/residency facts one worker event carries: the
/// expert-mode transition, the latest snapshot (or its clearing), and the
/// expert-residency table.
fn publish_observed_memory_facts(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    expert_memory_mode: Option<ExpertMemoryMode>,
    mlx_memory_snapshot: Option<WorkerMlxMemorySnapshot>,
    expert_residency: Option<WorkerExpertResidencySnapshot>,
) {
    if let Some(expert_memory_mode) = expert_memory_mode {
        publish_expert_memory_mode(health_snapshot, expert_memory_mode);
    }
    if let Some(mlx_memory_snapshot) = mlx_memory_snapshot {
        publish_latest_mlx_memory_snapshot(health_snapshot, mlx_memory_snapshot);
    } else {
        clear_latest_mlx_memory_snapshot(health_snapshot);
    }
    if let Some(expert_residency) = expert_residency {
        crate::worker::health::publish_worker_expert_residency(health_snapshot, expert_residency);
    }
}

/// The request an image, speech, decisions, embeddings, or transcription event
/// belongs to, or `None` for any other event.
fn stepped_event_request_id(worker_event: &WorkerEvent) -> Option<RequestId> {
    match worker_event {
        WorkerEvent::DecisionTrainingProgress { request_id, .. }
        | WorkerEvent::DecisionModelTrained { request_id, .. }
        | WorkerEvent::DecisionsCompleted { request_id, .. }
        | WorkerEvent::DecisionsFailed { request_id, .. }
        | WorkerEvent::DecisionsFinalized { request_id, .. }
        | WorkerEvent::EmbeddingsCompleted { request_id, .. }
        | WorkerEvent::EmbeddingsFailed { request_id, .. }
        | WorkerEvent::EmbeddingsFinalized { request_id, .. }
        | WorkerEvent::ImageGenerationProgress { request_id, .. }
        | WorkerEvent::ImageGenerationCompleted { request_id, .. }
        | WorkerEvent::ImageGenerationFailed { request_id, .. }
        | WorkerEvent::ImageGenerationFinalized { request_id, .. }
        | WorkerEvent::SpeechSegmentSpoken { request_id, .. }
        | WorkerEvent::SpeechCompleted { request_id, .. }
        | WorkerEvent::SpeechFailed { request_id, .. }
        | WorkerEvent::SpeechFinalized { request_id, .. }
        | WorkerEvent::TranscriptionCompleted { request_id, .. }
        | WorkerEvent::TranscriptionFailed { request_id, .. }
        | WorkerEvent::TranscriptionFinalized { request_id, .. } => Some(*request_id),
        _ => None,
    }
}

/// A cancelled helper request's progress and outcome are drained; its
/// finalization acknowledges the cancel, and its cleanup snapshot obeys the
/// rules of its kind (image, speech, decisions, embeddings, or transcription).
///
/// A decision training reports progress every couple of seconds, so a
/// progress event is nearly always in flight when its caller leaves. Until
/// the drain knew these events, that event counted as a protocol violation
/// and the worker was killed and replaced: the training stopped, but only
/// by losing the loaded model, and only once the step in flight had ended.
fn react_to_stepped_cancellation_event(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    stepped_event: WorkerEvent,
) -> Result<CancellationEventReaction, WorkerControlError> {
    match stepped_event {
        WorkerEvent::ImageGenerationFinalized {
            mlx_memory_snapshot,
            ..
        } => {
            crate::worker::image_event::publish_image_finalized_memory_snapshot(
                health_snapshot,
                mlx_memory_snapshot,
            )?;
            Ok(CancellationEventReaction::Acknowledged)
        }
        WorkerEvent::DecisionsFinalized {
            mlx_memory_snapshot,
            ..
        }
        | WorkerEvent::EmbeddingsFinalized {
            mlx_memory_snapshot,
            ..
        }
        | WorkerEvent::SpeechFinalized {
            mlx_memory_snapshot,
            ..
        }
        | WorkerEvent::TranscriptionFinalized {
            mlx_memory_snapshot,
            ..
        } => {
            crate::worker::single_shot_event::publish_single_shot_finalized_memory_snapshot(
                health_snapshot,
                mlx_memory_snapshot,
            )?;
            Ok(CancellationEventReaction::Acknowledged)
        }
        _ => Ok(CancellationEventReaction::KeepDraining),
    }
}

/// A chat request's own progress, which simply stops mattering once it is cancelled.
fn is_progress_of_request(worker_event: &WorkerEvent, request_id: RequestId) -> bool {
    let event_request_id = match worker_event {
        WorkerEvent::Output { request_id, .. }
        | WorkerEvent::PrefillProgress { request_id, .. }
        | WorkerEvent::GenerationPreparationStarted { request_id, .. }
        | WorkerEvent::GenerationProgress { request_id, .. }
        | WorkerEvent::FirstDecodeCompleted { request_id, .. }
        | WorkerEvent::PromptWorkReuse { request_id, .. }
        | WorkerEvent::DraftingReport { request_id, .. } => *request_id,
        _ => return false,
    };
    event_request_id == request_id
}

/// Classifies one worker event during the cancellation drain: unsolicited
/// health/model-state events publish their facts, request-scoped progress
/// events are drained silently, the request's terminal/finalization event
/// clears any transient request progress (such as `model_load_in_flight` that
/// arrived mid-drain) and acknowledges the cancellation, and anything else
/// returns `UnexpectedCancellationEvent`.
fn react_to_cancellation_event(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    worker_event: WorkerEvent,
    request_id: RequestId,
    expects_stepped_finalization: bool,
) -> Result<CancellationEventReaction, WorkerControlError> {
    let worker_event = match try_apply_health_publication_event(
        worker_event,
        health_snapshot,
        HealthPublicationRequestContext::Cancelling,
    ) {
        HealthEventDispatch::Applied => return Ok(CancellationEventReaction::KeepDraining),
        HealthEventDispatch::Unhandled(unhandled_event) => *unhandled_event,
    };
    let reaction = if expects_stepped_finalization {
        // An image, speech, decisions, embeddings, or transcription request
        // emits its outcome before the finalization that acknowledges the
        // cancel; stray chat events with the same request ID must not acknowledge it early.
        match worker_event {
            stepped_event if stepped_event_request_id(&stepped_event) == Some(request_id) => {
                react_to_stepped_cancellation_event(health_snapshot, stepped_event)
            }
            unexpected_worker_event => {
                unexpected_cancellation_event(request_id, unexpected_worker_event)
            }
        }
    } else {
        react_to_non_stepped_cancellation_event(health_snapshot, worker_event, request_id)
    }?;
    if matches!(reaction, CancellationEventReaction::Acknowledged) {
        // Clear any transient `model_load_in_flight` banner or last-chunk
        // placement published while draining after the pre-cancel clear.
        clear_active_request_progress(health_snapshot);
    }
    Ok(reaction)
}

fn react_to_non_stepped_cancellation_event(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    worker_event: WorkerEvent,
    request_id: RequestId,
) -> Result<CancellationEventReaction, WorkerControlError> {
    match worker_event {
        progress_event if is_progress_of_request(&progress_event, request_id) => {
            Ok(CancellationEventReaction::KeepDraining)
        }
        WorkerEvent::GenerationFinalized {
            request_id: finalized_request_id,
            expert_memory_mode,
            mlx_memory_snapshot,
            expert_residency,
            ..
        } if finalized_request_id == request_id => {
            publish_observed_memory_facts(
                health_snapshot,
                expert_memory_mode,
                mlx_memory_snapshot,
                expert_residency,
            );
            Ok(CancellationEventReaction::KeepDraining)
        }
        WorkerEvent::Completed {
            request_id: completed_request_id,
            ..
        } if completed_request_id == request_id => Ok(CancellationEventReaction::Acknowledged),
        WorkerEvent::Failed {
            request_id: failed_request_id,
            ..
        } if failed_request_id == request_id => Ok(CancellationEventReaction::Acknowledged),
        unexpected_worker_event => {
            unexpected_cancellation_event(request_id, unexpected_worker_event)
        }
    }
}

fn unexpected_cancellation_event(
    request_id: RequestId,
    unexpected_worker_event: WorkerEvent,
) -> Result<CancellationEventReaction, WorkerControlError> {
    Err(WorkerControlError::UnexpectedCancellationEvent {
        request_id: request_id.value(),
        unexpected_worker_event_summary: unexpected_worker_event.diagnostic_summary(),
    })
}

pub(in crate::worker) async fn contain_worker_failure(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_request: &mut Option<ActiveWorkerRequest>,
    operation_error: WorkerControlError,
) {
    let worker_process_id = worker_process.process_id();
    tracing::error!(
        error = %operation_error,
        worker_process_id = ?worker_process_id,
        "worker failed; terminating local worker process"
    );
    fail_active_generation(
        active_request,
        ChatGenerationStreamErrorCode::WorkerUnavailable,
    );
    publish_activity(health_snapshot, WorkerActivity::Idle);
    clear_active_request_progress(health_snapshot);
    match worker_process.force_terminate().await {
        Ok(worker_termination_outcome) => {
            tracing::error!(
                worker_process_id = ?worker_process_id,
                worker_termination_outcome = ?worker_termination_outcome,
                "local worker process terminated after failure"
            );
        }
        Err(cleanup_error) => {
            tracing::error!(
                error = %cleanup_error,
                worker_process_id = ?worker_process_id,
                "failed to terminate local worker process"
            );
        }
    }
    publish_health(
        health_snapshot,
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
    );
}

pub(in crate::worker) fn fail_active_generation(
    active_request: &mut Option<ActiveWorkerRequest>,
    error_code: ChatGenerationStreamErrorCode,
) {
    match active_request.take() {
        Some(ActiveWorkerRequest::Chat(failed_slots)) => {
            for failed_generation in failed_slots.into_vec() {
                let _send_outcome = chat_generation_executor::try_send_stream_event(
                    &failed_generation.stream_event_sender,
                    ChatGenerationStreamEvent::Error(error_code),
                );
            }
        }
        Some(ActiveWorkerRequest::Image(failed_image)) => {
            let _send_outcome = failed_image
                .image_result_sender
                .try_send(Err(crate::ImageGenerationExecutionError::WorkerUnavailable));
        }
        Some(
            failed_helper_request @ (ActiveWorkerRequest::Embeddings(_)
            | ActiveWorkerRequest::Decisions(_)
            | ActiveWorkerRequest::Speech(_)
            | ActiveWorkerRequest::Transcription(_)),
        ) => fail_active_helper_request(failed_helper_request),
        None => {}
    }
}

/// Tells the caller of a failed embeddings, decisions, speech, or
/// transcription request that the worker is gone. Chat and image requests are
/// answered by their own arms above, so they are left alone here.
fn fail_active_helper_request(failed_request: ActiveWorkerRequest) {
    if let ActiveWorkerRequest::Embeddings(failed_embeddings) = &failed_request {
        let _send_outcome = failed_embeddings
            .result_sender
            .try_send(Err(crate::EmbeddingsExecutionError::WorkerUnavailable));
    }
    if let ActiveWorkerRequest::Decisions(failed_decisions) = &failed_request {
        let _send_outcome = failed_decisions
            .result_sender
            .try_send(Err(crate::DecisionsExecutionError::WorkerUnavailable));
    }
    fail_active_audio_request(&failed_request);
}

fn fail_active_audio_request(failed_request: &ActiveWorkerRequest) {
    if let ActiveWorkerRequest::Speech(failed_speech) = failed_request {
        let _send_outcome = failed_speech
            .speech_result_sender
            .try_send(Err(crate::SpeechExecutionError::WorkerUnavailable));
    }
    if let ActiveWorkerRequest::Transcription(failed_transcription) = failed_request {
        let _send_outcome = failed_transcription
            .result_sender
            .try_send(Err(crate::TranscriptionExecutionError::WorkerUnavailable));
    }
}

pub(in crate::worker) async fn close_worker_if_running(worker_process: &mut WorkerProcess) {
    if worker_process.process_id().is_some()
        && let Err(shutdown_error) = worker_process.close().await
    {
        tracing::error!(error = %shutdown_error, "failed to close worker");
    }
}

/// Publishes the shutdown health transition, fails any active generation,
/// and closes the worker process, returning the termination outcome for the
/// shutdown reply.
pub(in crate::worker) async fn shutdown_worker(
    worker_process: &mut WorkerProcess,
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    active_request: &mut Option<ActiveWorkerRequest>,
) -> Result<WorkerTerminationOutcome, WorkerControlError> {
    publish_health(
        health_snapshot,
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Unavailable),
    );
    fail_active_generation(
        active_request,
        ChatGenerationStreamErrorCode::WorkerUnavailable,
    );
    publish_activity(health_snapshot, WorkerActivity::Idle);
    clear_active_request_progress(health_snapshot);
    if worker_process.process_id().is_some() {
        worker_process.close().await
    } else {
        Ok(WorkerTerminationOutcome::Graceful {
            process_exit_successful: true,
        })
    }
}

#[cfg(test)]
#[path = "containment_tests.rs"]
mod containment_tests;
