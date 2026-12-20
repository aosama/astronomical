//! The non-command branches of the worker loop's `select!`, extracted from
//! `run_worker`: reacting to a worker-process event, the model-load deadline,
//! the stream/disconnect deadlines, and the idle telemetry tick.
//!
//! Each unit mirrors the inlined branch body it replaced — same error strings,
//! same `is_ready` transitions, same log fields. The pure failure-class
//! decision is kept separate so it can be unit-tested on its own.

use tokio::time::Instant;

use crate::worker::event_handler::handle_worker_event;
use crate::worker::loop_types::{ActiveWorkerRequest, WorkerLoopRuntime};
use crate::worker::process::containment::{cancel_active_generation, contain_worker_failure};
use crate::worker::process::load_deadline::ModelLoadBudget;
use crate::{ImageGenerationExecutionError, WorkerControlError};

/// How the worker loop reacts to a worker-process event that failed to handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::worker) enum WorkerEventReaction {
    /// The HTTP stream stopped consuming output; cancel the active request but
    /// keep the worker (stream backpressure is recoverable).
    CancelActiveGeneration,
    /// A genuine worker failure: contain it and mark the worker unready.
    ContainWorkerFailure,
}

/// Classifies an event-handling error. Stream backpressure is the only
/// recoverable class; everything else is a worker failure.
pub(in crate::worker) fn worker_event_reaction_to_failure(
    control_error: &WorkerControlError,
) -> WorkerEventReaction {
    if matches!(control_error, WorkerControlError::StreamBackpressure) {
        WorkerEventReaction::CancelActiveGeneration
    } else {
        WorkerEventReaction::ContainWorkerFailure
    }
}

/// Reacts to one worker-process event outcome: maps the failure class to a
/// cancellation or a containment, and marks the worker unready on failure.
/// Mirrors the inlined `worker_process.next_event()` branch.
pub(in crate::worker) async fn react_to_worker_event_outcome(
    runtime: &mut WorkerLoopRuntime,
    worker_event_outcome: Result<Option<ipc_protocol::WorkerEvent>, WorkerControlError>,
) {
    match worker_event_outcome {
        Ok(Some(worker_event)) => {
            extend_startup_model_load_deadline_if_applicable(runtime, &worker_event);
            runtime
                .coresident_audio_tracker
                .note_worker_event(&worker_event);
            let event_outcome = dispatch_worker_event_for_runtime(runtime, worker_event);
            if let Err(event_handling_error) = event_outcome {
                if worker_event_reaction_to_failure(&event_handling_error)
                    == WorkerEventReaction::CancelActiveGeneration
                {
                    tracing::warn!("HTTP stream stopped consuming output; cancelling request");
                    cancel_active_generation(
                        &mut runtime.worker_process,
                        &runtime.health_snapshot,
                        &mut runtime.active_generation,
                        runtime.cancellation_acknowledgement_timeout,
                        runtime.model_load_timeout,
                        &mut runtime.is_ready,
                    )
                    .await;
                } else {
                    contain_worker_failure(
                        &mut runtime.worker_process,
                        &runtime.health_snapshot,
                        &mut runtime.active_generation,
                        event_handling_error,
                    )
                    .await;
                    runtime.is_ready = false;
                }
            }
        }
        Ok(None) => {
            contain_worker_failure(
                &mut runtime.worker_process,
                &runtime.health_snapshot,
                &mut runtime.active_generation,
                WorkerControlError::WorkerEventStreamClosed,
            )
            .await;
            runtime.is_ready = false;
        }
        Err(worker_event_error) => {
            contain_worker_failure(
                &mut runtime.worker_process,
                &runtime.health_snapshot,
                &mut runtime.active_generation,
                worker_event_error,
            )
            .await;
            runtime.is_ready = false;
        }
    }
}

/// Cancels the active request and marks the worker unready. The four
/// disconnect/deadline branches of the `select!` used to call
/// `cancel_active_generation` with these exact arguments verbatim.
pub(in crate::worker) async fn cancel_active_request(runtime: &mut WorkerLoopRuntime) {
    cancel_active_generation(
        &mut runtime.worker_process,
        &runtime.health_snapshot,
        &mut runtime.active_generation,
        runtime.cancellation_acknowledgement_timeout,
        runtime.model_load_timeout,
        &mut runtime.is_ready,
    )
    .await;
}

/// Dispatches one worker event through `handle_worker_event` and drops the
/// startup load budget once the worker becomes ready.
fn dispatch_worker_event_for_runtime(
    runtime: &mut WorkerLoopRuntime,
    worker_event: ipc_protocol::WorkerEvent,
) -> Result<(), WorkerControlError> {
    handle_worker_event(
        worker_event,
        &runtime.health_snapshot,
        &mut runtime.is_ready,
        &mut runtime.model_load_deadline,
        &mut runtime.active_generation,
        &mut runtime.performance_log,
        &mut runtime.completion_log,
    )?;
    if runtime.is_ready {
        runtime.startup_model_load_budget = None;
    }
    Ok(())
}

/// Advances the startup model-load deadline when the initial worker reports
/// genuine load progress (such as `CompilingNeuralEngine` or completed units).
fn extend_startup_model_load_deadline_if_applicable(
    runtime: &mut WorkerLoopRuntime,
    worker_event: &ipc_protocol::WorkerEvent,
) {
    if runtime.is_ready {
        return;
    }
    let ipc_protocol::WorkerEvent::ModelLoadInFlight {
        model_load_in_flight,
    } = worker_event
    else {
        return;
    };
    let observed_at = Instant::now();
    let startup_budget = runtime
        .startup_model_load_budget
        .get_or_insert_with(|| ModelLoadBudget::start(observed_at, runtime.model_load_timeout));
    startup_budget.observe_model_load_in_flight(observed_at, model_load_in_flight);
    runtime.model_load_deadline = Some(startup_budget.next_deadline());
}

/// Contains a model-load timeout and resets the deadline for the next attempt.
/// Mirrors the inlined `wait_for_deadline(model_load_deadline)` branch,
/// including the reset-only-while-running rule.
pub(in crate::worker) async fn fail_model_load_deadline(runtime: &mut WorkerLoopRuntime) {
    let model_load_timeout_millis = runtime
        .startup_model_load_budget
        .map_or(runtime.model_load_timeout.as_millis(), |budget| {
            budget.effective_timeout_millis()
        });
    contain_worker_failure(
        &mut runtime.worker_process,
        &runtime.health_snapshot,
        &mut runtime.active_generation,
        WorkerControlError::ModelLoadTimeout {
            model_load_timeout_millis,
        },
    )
    .await;
    if runtime.worker_process.process_id().is_some() {
        let next_budget = ModelLoadBudget::start(Instant::now(), runtime.model_load_timeout);
        runtime.model_load_deadline = Some(next_budget.next_deadline());
        runtime.startup_model_load_budget = Some(next_budget);
    } else {
        runtime.model_load_deadline = None;
        runtime.startup_model_load_budget = None;
    }
}

/// Sends `DeadlineExceeded` to the active image request's result channel, if
/// the active request is an image. Mirrors the inlined
/// `wait_for_image_execution_deadline` branch's pre-cancel send.
pub(in crate::worker) fn send_image_deadline_exceeded(
    active_generation: &Option<ActiveWorkerRequest>,
) {
    if let Some(ActiveWorkerRequest::Image(active_image)) = active_generation.as_ref() {
        let _send_outcome = active_image
            .image_result_sender
            .try_send(Err(ImageGenerationExecutionError::DeadlineExceeded));
    }
}

/// Tells the caller of a transcription request that it ran past its deadline
/// before cancellation drops its active slot, so the REST layer answers with
/// HTTP 408 instead of 503 `worker_unavailable`.
pub(in crate::worker) fn send_single_shot_deadline_exceeded(
    active_generation: &Option<ActiveWorkerRequest>,
) {
    if let Some(ActiveWorkerRequest::Transcription(active_transcription)) =
        active_generation.as_ref()
    {
        let _send_outcome = active_transcription.result_sender.try_send(Err(
            crate::TranscriptionExecutionError::WorkerFailure(
                transcription_contract::TranscriptionFailure::Cancelled,
            ),
        ));
    }
}

/// Tells the caller of an image or speech request that ran past its bounds;
/// the cancellation that follows frees the worker.
pub(in crate::worker) fn send_stepped_deadline_exceeded(
    active_generation: &Option<ActiveWorkerRequest>,
) {
    send_image_deadline_exceeded(active_generation);
    send_speech_deadline_exceeded(active_generation);
}

/// Tells the caller of a speech request that ran past its bounds: its audio
/// was too long for one request, or it ran out of time.
fn send_speech_deadline_exceeded(active_generation: &Option<ActiveWorkerRequest>) {
    if let Some(ActiveWorkerRequest::Speech(active_speech)) = active_generation.as_ref() {
        let speech_error = if active_speech.has_exceeded_audio_limit {
            crate::SpeechExecutionError::WorkerFailure(
                speech_contract::SpeechFailure::invalid_request(
                    crate::worker::speech_event::AUDIO_TOO_LONG_REASON,
                ),
            )
        } else {
            crate::SpeechExecutionError::DeadlineExceeded
        };
        let _send_outcome = active_speech
            .speech_result_sender
            .try_send(Err(speech_error));
    }
}

/// Requests idle MLX memory telemetry when a model is loaded. Mirrors the
/// inlined idle-telemetry branch body.
pub(in crate::worker) async fn sample_idle_mlx_memory_telemetry(
    runtime: &mut WorkerLoopRuntime,
    has_loaded_model: bool,
) {
    if has_loaded_model
        && let Err(memory_sample_error) = runtime.worker_process.sample_mlx_memory().await
    {
        tracing::warn!(error = %memory_sample_error, "could not request idle MLX memory telemetry");
    }
}
