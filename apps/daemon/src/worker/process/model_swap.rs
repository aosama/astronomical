use std::sync::{Arc, RwLock};

use ipc_protocol::{
    WorkerEvent, WorkerLoadedModelRuntimeConfiguration, WorkerRuntimeFeatureConfiguration,
};

use tokio::time::timeout;

use crate::worker::event_handler;
use crate::worker::health;
use crate::worker::loop_types::WorkerLoopState;
use crate::{WorkerControlError, WorkerHealthSnapshot};

/// Result of waiting for a worker model-swap acknowledgement.
pub(in crate::worker) enum ModelSwapWaitOutcome {
    Loaded,
    Rejected { model_load_failure_reason: String },
}

/// The swap acknowledgement pieces staged while draining queued events.
struct StagedModelSwapAcknowledgement {
    model_swap_event: Option<WorkerEvent>,
    runtime_configuration: Option<WorkerRuntimeFeatureConfiguration>,
}

impl StagedModelSwapAcknowledgement {
    fn new() -> Self {
        Self {
            model_swap_event: None,
            runtime_configuration: None,
        }
    }
}

/// The swap contract the caller expects the worker to acknowledge.
struct ExpectedModelSwap<'a> {
    configuration_generation: Option<&'a str>,
    model_runtime_configuration: &'a WorkerLoadedModelRuntimeConfiguration,
}

/// What one drained worker event means for the pending swap wait.
enum ModelSwapEventReaction {
    /// Not a swap terminator; keep draining queued events.
    AwaitNextWorkerEvent,
    /// The worker rejected the swap; the wait ends with this outcome.
    SwapFailed(ModelSwapWaitOutcome),
}

/// Drains worker events until the model swap succeeds or is rejected.
///
/// Process-scoped telemetry and configuration events may have been queued
/// before `SwapModel`. They remain valid while the swap acknowledgement is
/// pending and must update daemon health rather than terminate the worker.
pub(in crate::worker) async fn wait_for_model_swap(
    worker_loop_state: &mut WorkerLoopState<'_>,
    expected_configuration_generation: Option<&str>,
    expected_model_runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
) -> Result<ModelSwapWaitOutcome, WorkerControlError> {
    // The swap wait never applies the load budget itself (callers wrap it in
    // their own timeout), so the state's timeout field stays untouched here.
    let expected_model_swap = ExpectedModelSwap {
        configuration_generation: expected_configuration_generation,
        model_runtime_configuration: expected_model_runtime_configuration,
    };
    let mut staged_model_swap = StagedModelSwapAcknowledgement::new();
    loop {
        let worker_event = match await_next_worker_event(worker_loop_state).await {
            Ok(Some(worker_event)) => worker_event,
            Ok(None) => return Err(WorkerControlError::WorkerEventStreamClosed),
            Err(worker_event_error) => return Err(worker_event_error),
        };
        let worker_event_reaction = react_to_worker_event_while_awaiting_model_swap(
            worker_loop_state,
            &mut staged_model_swap,
            worker_event,
            &expected_model_swap,
        )?;
        if let ModelSwapEventReaction::SwapFailed(model_swap_wait_outcome) = worker_event_reaction {
            return Ok(model_swap_wait_outcome);
        }
        if let Some(model_swap_wait_outcome) = finish_staged_model_swap(
            worker_loop_state,
            &mut staged_model_swap,
            &expected_model_swap,
        )? {
            return Ok(model_swap_wait_outcome);
        }
    }
}

/// Waits for the worker to finish the swap inside the load budget.
pub(in crate::worker) async fn wait_for_model_swap_within_budget(
    worker_loop_state: &mut WorkerLoopState<'_>,
    expected_configuration_generation: Option<&str>,
    expected_model_runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
) -> Result<ModelSwapWaitOutcome, WorkerControlError> {
    let model_load_budget = worker_loop_state.model_load_timeout;
    let timed_swap_wait = timeout(
        model_load_budget,
        wait_for_model_swap(
            &mut WorkerLoopState {
                worker_process: &mut *worker_loop_state.worker_process,
                health_snapshot: worker_loop_state.health_snapshot,
                is_ready: &mut *worker_loop_state.is_ready,
                model_load_deadline: &mut *worker_loop_state.model_load_deadline,
                active_request: &mut *worker_loop_state.active_request,
                performance_log: &mut *worker_loop_state.performance_log,
                completion_log: &mut *worker_loop_state.completion_log,
                model_load_timeout: worker_loop_state.model_load_timeout,
            },
            expected_configuration_generation,
            expected_model_runtime_configuration,
        ),
    )
    .await;
    match timed_swap_wait {
        Ok(model_swap_outcome) => model_swap_outcome,
        Err(_elapsed) => Err(WorkerControlError::ModelLoadTimeout {
            model_load_timeout_millis: model_load_budget.as_millis(),
        }),
    }
}

/// Polls the next worker event; `None` means the event stream closed.
async fn await_next_worker_event(
    worker_loop_state: &mut WorkerLoopState<'_>,
) -> Result<Option<WorkerEvent>, WorkerControlError> {
    worker_loop_state.worker_process.next_event().await
}

/// Classifies one drained worker event against the pending swap: stage the
/// model acknowledgement, apply a rejection, or route the event onward.
fn react_to_worker_event_while_awaiting_model_swap(
    worker_loop_state: &mut WorkerLoopState<'_>,
    staged_model_swap: &mut StagedModelSwapAcknowledgement,
    worker_event: WorkerEvent,
    expected_model_swap: &ExpectedModelSwap<'_>,
) -> Result<ModelSwapEventReaction, WorkerControlError> {
    match worker_event {
        model_swapped_event @ WorkerEvent::ModelSwapped { .. } => {
            stage_model_swap_acknowledgement(
                staged_model_swap,
                model_swapped_event,
                expected_model_swap,
            )?;
            crate::problem_reports::record_flight_event(
                crate::problem_reports::FlightEvent::ModelLoaded,
            );
            Ok(ModelSwapEventReaction::AwaitNextWorkerEvent)
        }
        WorkerEvent::ModelSwapFailed {
            loaded_model_remains_ready,
            model_load_failure_reason,
        } => Ok(ModelSwapEventReaction::SwapFailed(reject_model_swap(
            worker_loop_state,
            loaded_model_remains_ready,
            model_load_failure_reason,
            expected_model_swap.model_runtime_configuration.model_id(),
        ))),
        interleaved_worker_event => {
            process_interleaved_worker_event(
                worker_loop_state,
                staged_model_swap,
                interleaved_worker_event,
                expected_model_swap,
            )?;
            Ok(ModelSwapEventReaction::AwaitNextWorkerEvent)
        }
    }
}

/// Stages a `ModelSwapped` acknowledgement after validating it; a second
/// acknowledgement while one is staged is a protocol violation.
fn stage_model_swap_acknowledgement(
    staged_model_swap: &mut StagedModelSwapAcknowledgement,
    model_swapped_event: WorkerEvent,
    expected_model_swap: &ExpectedModelSwap<'_>,
) -> Result<(), WorkerControlError> {
    if staged_model_swap.model_swap_event.is_some() {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "duplicate model swap acknowledgement",
        });
    }
    validate_model_swap_event(
        &model_swapped_event,
        expected_model_swap.model_runtime_configuration,
    )?;
    staged_model_swap.model_swap_event = Some(model_swapped_event);
    Ok(())
}

/// Applies a swap rejection: a failed first load leaves a healthy
/// model-less worker, while a failed replacement keeps the prior model's
/// health snapshot intact.
fn reject_model_swap(
    worker_loop_state: &mut WorkerLoopState<'_>,
    loaded_model_remains_ready: bool,
    model_load_failure_reason: String,
    requested_model_id: &str,
) -> ModelSwapWaitOutcome {
    crate::problem_reports::record_flight_event(
        crate::problem_reports::FlightEvent::ModelLoadFailed,
    );
    crate::problem_reports::report_model_load_failure(
        &model_load_failure_reason,
        requested_model_id,
    );
    // The load that was reporting progress has ended, so a prior model that
    // stays ready must not keep showing it as still preparing.
    health::publish_model_load_in_flight(worker_loop_state.health_snapshot, None);
    // A failed first load leaves a healthy model-less worker. A
    // failed replacement may leave the prior model ready; its
    // existing health snapshot must remain intact in that case.
    if !loaded_model_remains_ready {
        let WorkerLoopState {
            health_snapshot, ..
        } = worker_loop_state;
        let health_snapshot = *health_snapshot;
        let mlx_memory_ceilings = health_snapshot
            .read()
            .map(|worker_health_snapshot| {
                (
                    worker_health_snapshot.machine_mlx_memory_ceiling_bytes,
                    worker_health_snapshot.mlx_memory_ceiling_bytes,
                    worker_health_snapshot.minimum_mlx_memory_ceiling_bytes,
                    worker_health_snapshot.wired_residency_budget_bytes,
                )
            })
            .unwrap_or((0, 0, 1, None));
        health::publish_health(
            health_snapshot,
            WorkerHealthSnapshot::ready_without_model_with_memory_limits(
                mlx_memory_ceilings.0,
                mlx_memory_ceilings.1,
                mlx_memory_ceilings.2,
                mlx_memory_ceilings.3,
            ),
        );
    }
    tracing::warn!(
        loaded_model_remains_ready,
        model_load_failure_reason,
        "worker rejected the requested model while remaining responsive"
    );
    ModelSwapWaitOutcome::Rejected {
        model_load_failure_reason,
    }
}

/// Routes one non-swap worker event while the swap acknowledgement is
/// pending: stage a matching runtime-policy acknowledgement, or hand the
/// event to the central handler.
fn process_interleaved_worker_event(
    worker_loop_state: &mut WorkerLoopState<'_>,
    staged_model_swap: &mut StagedModelSwapAcknowledgement,
    interleaved_worker_event: WorkerEvent,
    expected_model_swap: &ExpectedModelSwap<'_>,
) -> Result<(), WorkerControlError> {
    // Do not enumerate supposedly harmless events here. The
    // central handler accepts process-scoped updates and rejects
    // generation events whose active-request contract is absent.
    let interleaved_worker_event_summary = interleaved_worker_event.diagnostic_summary();
    let is_staged_runtime_acknowledgement = stage_runtime_policy_acknowledgement(
        staged_model_swap,
        &interleaved_worker_event,
        expected_model_swap,
    )?;
    if !is_staged_runtime_acknowledgement {
        dispatch_worker_event(worker_loop_state, interleaved_worker_event)?;
        tracing::debug!(
            worker_event = interleaved_worker_event_summary,
            "processed interleaved worker event while awaiting model swap"
        );
    }
    Ok(())
}

/// Stages the `RuntimeFeatureConfigurationApplied` acknowledgement that must
/// pair with the swap when the swap carries a configuration generation.
/// Returns whether the event was consumed as that acknowledgement; every
/// other event is left for the central handler.
fn stage_runtime_policy_acknowledgement(
    staged_model_swap: &mut StagedModelSwapAcknowledgement,
    worker_event: &WorkerEvent,
    expected_model_swap: &ExpectedModelSwap<'_>,
) -> Result<bool, WorkerControlError> {
    let WorkerEvent::RuntimeFeatureConfigurationApplied {
        worker_runtime_feature_configuration,
    } = worker_event
    else {
        return Ok(false);
    };
    let Some(expected_configuration_generation) = expected_model_swap.configuration_generation
    else {
        return Ok(false);
    };
    if worker_runtime_feature_configuration.configuration_generation
        != expected_configuration_generation
        || worker_runtime_feature_configuration.loaded_model.as_ref()
            != Some(expected_model_swap.model_runtime_configuration)
    {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "model swap runtime policy acknowledgement mismatch",
        });
    }
    if staged_model_swap
        .runtime_configuration
        .replace(worker_runtime_feature_configuration.clone())
        .is_some()
    {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "duplicate model swap runtime policy acknowledgement",
        });
    }
    Ok(true)
}

/// Hands one drained worker event to the central handler so both event
/// loops enforce the same protocol rules on daemon-owned state.
fn dispatch_worker_event(
    worker_loop_state: &mut WorkerLoopState<'_>,
    interleaved_worker_event: WorkerEvent,
) -> Result<(), WorkerControlError> {
    let WorkerLoopState {
        health_snapshot,
        is_ready,
        model_load_deadline,
        active_request,
        performance_log,
        completion_log,
        ..
    } = worker_loop_state;
    let health_snapshot = *health_snapshot;
    let is_ready = &mut **is_ready;
    let model_load_deadline = &mut **model_load_deadline;
    let active_request = &mut **active_request;
    let performance_log = &mut **performance_log;
    let completion_log = &mut **completion_log;
    event_handler::handle_worker_event(
        interleaved_worker_event,
        health_snapshot,
        is_ready,
        model_load_deadline,
        active_request,
        performance_log,
        completion_log,
    )
}

/// Publishes the swap once both the `ModelSwapped` acknowledgement and (when
/// the swap carries a configuration generation) its runtime-policy pair are
/// staged. Returns `None` while the wait must keep draining events.
fn finish_staged_model_swap(
    worker_loop_state: &mut WorkerLoopState<'_>,
    staged_model_swap: &mut StagedModelSwapAcknowledgement,
    expected_model_swap: &ExpectedModelSwap<'_>,
) -> Result<Option<ModelSwapWaitOutcome>, WorkerControlError> {
    let policy_is_ready = expected_model_swap.configuration_generation.is_none()
        || staged_model_swap.runtime_configuration.is_some();
    if staged_model_swap.model_swap_event.is_some() && policy_is_ready {
        let WorkerLoopState {
            health_snapshot, ..
        } = worker_loop_state;
        let health_snapshot = *health_snapshot;
        publish_staged_model_swap(
            health_snapshot,
            staged_model_swap.model_swap_event.take().ok_or(
                WorkerControlError::WorkerProtocolViolation {
                    description: "model swap acknowledgement staging failed",
                },
            )?,
            staged_model_swap.runtime_configuration.take(),
        )?;
        return Ok(Some(ModelSwapWaitOutcome::Loaded));
    }
    Ok(None)
}

fn validate_model_swap_event(
    model_swap_event: &WorkerEvent,
    expected_runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
) -> Result<(), WorkerControlError> {
    let WorkerEvent::ModelSwapped {
        model_id,
        capabilities,
        ..
    } = model_swap_event
    else {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "non-model event staged as model swap acknowledgement",
        });
    };
    if model_id != expected_runtime_configuration.model_id() {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "model swap identity acknowledgement mismatch",
        });
    }
    let capabilities_match_policy =
        capabilities_match_runtime_configuration(capabilities, expected_runtime_configuration);
    if !capabilities_match_policy {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "model swap capabilities acknowledgement mismatch",
        });
    }
    Ok(())
}

/// Whether the capabilities a worker announced for a swapped-in model are
/// the ones its runtime configuration promised: the right surface, no other
/// surface beside it, and the limits the policy set.
fn capabilities_match_runtime_configuration(
    capabilities: &ipc_protocol::WorkerModelCapabilities,
    expected_runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
) -> bool {
    match expected_runtime_configuration {
        WorkerLoadedModelRuntimeConfiguration::Autoregressive(configuration) => {
            capabilities.chat.as_ref().is_some_and(|chat_capabilities| {
                chat_capabilities.context_window == configuration.maximum_context_tokens
                    && chat_capabilities.max_output_tokens == configuration.maximum_output_tokens
                    && chat_capabilities.max_input_tokens
                        == configuration.maximum_context_tokens.saturating_sub(1)
            }) && capabilities.image_generation.is_none()
        }
        WorkerLoadedModelRuntimeConfiguration::ImageGeneration(_) => {
            capabilities.chat.is_none() && capabilities.image_generation.is_some()
        }
        helper_configuration => {
            helper_capabilities_match_runtime_configuration(capabilities, helper_configuration)
        }
    }
}

/// The same check for a helper model (embeddings, decisions or speech): it
/// offers its own surface and none of chat, images or the other helpers.
fn helper_capabilities_match_runtime_configuration(
    capabilities: &ipc_protocol::WorkerModelCapabilities,
    expected_runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
) -> bool {
    let offers_only_helper_surfaces =
        capabilities.chat.is_none() && capabilities.image_generation.is_none();
    let offered_helper_surface_count = usize::from(capabilities.embeddings.is_some())
        + usize::from(capabilities.decisions.is_some())
        + usize::from(capabilities.speech.is_some())
        + usize::from(capabilities.transcription.is_some());
    offers_only_helper_surfaces
        && offered_helper_surface_count == 1
        && helper_surface_matches(capabilities, expected_runtime_configuration)
}

/// Whether the one helper surface offered is the configured one, with the
/// limits the policy set.
fn helper_surface_matches(
    capabilities: &ipc_protocol::WorkerModelCapabilities,
    expected_runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
) -> bool {
    match expected_runtime_configuration {
        WorkerLoadedModelRuntimeConfiguration::Embeddings(_) => capabilities.embeddings.is_some(),
        WorkerLoadedModelRuntimeConfiguration::Decisions(configuration) => {
            capabilities.decisions.is_some_and(|decision_capabilities| {
                decision_capabilities.maximum_tokens_per_question
                    == configuration.maximum_tokens_per_question
            })
        }
        WorkerLoadedModelRuntimeConfiguration::Speech(_) => capabilities.speech.is_some(),
        WorkerLoadedModelRuntimeConfiguration::Transcription(_) => {
            capabilities.transcription.is_some()
        }
        _ => false,
    }
}

fn publish_staged_model_swap(
    health_snapshot: &Arc<RwLock<WorkerHealthSnapshot>>,
    model_swap_event: WorkerEvent,
    runtime_configuration: Option<WorkerRuntimeFeatureConfiguration>,
) -> Result<(), WorkerControlError> {
    let WorkerEvent::ModelSwapped {
        model_id,
        capabilities,
        expert_memory_mode,
        minimum_mlx_memory_ceiling_bytes,
    } = model_swap_event
    else {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "non-model event staged as model swap acknowledgement",
        });
    };
    let Ok(mut current_health_snapshot) = health_snapshot.write() else {
        return Err(WorkerControlError::WorkerProtocolViolation {
            description: "worker health lock is unavailable",
        });
    };
    let mut replacement_health_snapshot = WorkerHealthSnapshot::ready_with_replacement_model(
        model_id,
        capabilities,
        minimum_mlx_memory_ceiling_bytes,
        &current_health_snapshot,
    );
    replacement_health_snapshot.expert_memory_mode = expert_memory_mode;
    // The replacement announces its own Neural Engine status right after this.
    replacement_health_snapshot.neural_engine_prefill = None;
    if let Some(runtime_configuration) = runtime_configuration {
        replacement_health_snapshot.worker_runtime_feature_configuration =
            Some(runtime_configuration);
    }
    *current_health_snapshot = replacement_health_snapshot;
    Ok(())
}

#[cfg(test)]
#[path = "model_swap_tests.rs"]
mod model_swap_tests;
