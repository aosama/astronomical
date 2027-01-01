//! Owns generation admission for the worker loop.
//!
//! Keeping model selection, IPC-size rejection, and active-request publication
//! together prevents the event loop from exposing partially started requests.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::time::Instant;

use crate::worker::loop_types::{
    ActiveChatSlots, ActiveGeneration, ActiveWorkerRequest, ChatSlotPermits, WorkerLoopState,
};
use crate::worker::request_start::{
    GenerationStartSender, WorkerStartDispatchOutcome, acknowledge_started_request_or_cancel,
    classify_worker_start_dispatch, contain_failed_worker, loaded_model_id,
    published_configuration_generation, settle_worker_start_dispatch,
    wait_for_loop_startup_runtime_configuration,
};
use crate::{
    GenerationStartError, RuntimeModelPolicy, WorkerActivity, WorkerControlError,
    worker::health::publish_activity,
    worker::process::model_swap::{ModelSwapWaitOutcome, wait_for_model_swap_within_budget},
};

/// The model-selection outcome: proceed, or the start failure the caller
/// answers with (the swap-failure case carries the process error because the
/// caller contains it after answering).
enum ModelSelectionOutcome {
    Proceed,
    Rejected(GenerationStartError),
    SwapFailed(WorkerControlError),
}

/// What the loop owns once the worker has started a chat generation.
struct StartedChatGeneration {
    slot_permits: ChatSlotPermits,
    request_id: ipc_protocol::RequestId,
    request_max_output_tokens: Option<u16>,
    stream_event_sender: tokio::sync::mpsc::Sender<crate::ChatGenerationStreamEvent>,
    chat_work: crate::worker::loop_types::ChatWork,
}

pub(in crate::worker) async fn handle_generate_command(
    worker_loop_state: &mut WorkerLoopState<'_>,
    slot_permits: ChatSlotPermits,
    queued_chat_request: crate::worker::loop_types::QueuedChatRequest,
    start_sender: GenerationStartSender,
    stream_event_sender: tokio::sync::mpsc::Sender<crate::ChatGenerationStreamEvent>,
    model_policy_catalog: &Arc<HashMap<String, RuntimeModelPolicy>>,
    cancellation_acknowledgement_timeout: Duration,
) -> Result<(), WorkerControlError> {
    let chat_work = queued_chat_request.chat_work;
    let generation_command = queued_chat_request.generation_command;
    let Some(start_sender) = admit_or_reject_chat_slot(
        worker_loop_state,
        &generation_command.model,
        generation_command.request_id,
        chat_work,
        start_sender,
    ) else {
        return Ok(());
    };
    wait_for_loop_startup_runtime_configuration(worker_loop_state).await?;
    let model_selection_outcome = ensure_requested_model_loaded(
        worker_loop_state,
        &generation_command.model,
        model_policy_catalog,
    )
    .await?;
    let Some(start_sender) =
        settle_model_selection(worker_loop_state, model_selection_outcome, start_sender).await
    else {
        return Ok(());
    };
    let request_id = generation_command.request_id;
    let request_max_output_tokens = generation_command.settings.max_output_tokens;
    let generation_start_outcome = start_worker_generation_or_reject(
        worker_loop_state,
        request_id,
        generation_command,
        chat_work,
    )
    .await;
    let Some(start_sender) =
        settle_worker_start_dispatch(worker_loop_state, generation_start_outcome, start_sender)
            .await
    else {
        return Ok(());
    };
    activate_started_generation(
        worker_loop_state,
        StartedChatGeneration {
            slot_permits,
            request_id,
            request_max_output_tokens,
            stream_event_sender,
            chat_work,
        },
        start_sender,
        cancellation_acknowledgement_timeout,
    )
    .await;
    Ok(())
}

/// Ends the request when model selection stopped it, answering the start
/// sender, and hands the sender back when the request goes on. A failed swap
/// contains the worker before the answer goes out.
async fn settle_model_selection(
    worker_loop_state: &mut WorkerLoopState<'_>,
    model_selection_outcome: ModelSelectionOutcome,
    start_sender: GenerationStartSender,
) -> Option<GenerationStartSender> {
    match model_selection_outcome {
        ModelSelectionOutcome::Proceed => Some(start_sender),
        ModelSelectionOutcome::Rejected(start_failure) => {
            let _send_outcome = start_sender.send(Err(start_failure));
            None
        }
        ModelSelectionOutcome::SwapFailed(swap_error) => {
            contain_failed_worker(worker_loop_state, swap_error).await;
            let _send_outcome = start_sender.send(Err(GenerationStartError::WorkerUnavailable));
            None
        }
    }
}

/// Publishes the started generation as the loop's active request (or appends it
/// to an existing multi-slot chat set) and tells the caller it started. A caller
/// that already hung up has only its own generation cancelled at once.
async fn activate_started_generation(
    worker_loop_state: &mut WorkerLoopState<'_>,
    started_generation: StartedChatGeneration,
    start_sender: GenerationStartSender,
    cancellation_acknowledgement_timeout: Duration,
) {
    let request_id = started_generation.request_id;
    let active_chat_generation = build_active_chat_generation(
        started_generation.slot_permits,
        request_id,
        started_generation.request_max_output_tokens,
        started_generation.stream_event_sender,
        started_generation.chat_work,
    );
    if let Some(ActiveWorkerRequest::Chat(active_slots)) = worker_loop_state.active_request.as_mut()
    {
        active_slots.push(active_chat_generation);
        let activity = if active_slots.any_generating() {
            WorkerActivity::Generating
        } else {
            WorkerActivity::PromptProcessing
        };
        publish_activity(worker_loop_state.health_snapshot, activity);
        if start_sender.send(Ok(())).is_err() {
            if let Some(slot) = active_slots.find_mut(request_id) {
                slot.is_cancelling = true;
            }
            if let Err(cancel_error) = worker_loop_state
                .worker_process
                .cancel_generation(request_id)
                .await
            {
                contain_failed_worker(worker_loop_state, cancel_error).await;
            }
        }
        return;
    }
    *worker_loop_state.active_request = Some(ActiveWorkerRequest::Chat(ActiveChatSlots::solo(
        active_chat_generation,
    )));
    acknowledge_started_request_or_cancel(
        worker_loop_state,
        WorkerActivity::PromptProcessing,
        start_sender,
        cancellation_acknowledgement_timeout,
    )
    .await;
}

/// Allows concurrent chat generation when the requested model is already loaded
/// and active chat slots are below the worker's admitted parallel-slot count.
fn admit_or_reject_chat_slot(
    worker_loop_state: &WorkerLoopState<'_>,
    requested_model: &str,
    request_id: ipc_protocol::RequestId,
    chat_work: crate::worker::loop_types::ChatWork,
    start_sender: GenerationStartSender,
) -> Option<GenerationStartSender> {
    let Some(active_request) = worker_loop_state.active_request.as_ref() else {
        return Some(start_sender);
    };
    let can_admit_concurrent_slot = match active_request {
        ActiveWorkerRequest::Chat(slots)
            if chat_work == crate::worker::loop_types::ChatWork::Generate =>
        {
            let admitted_slots = worker_loop_state
                .health_snapshot
                .read()
                .ok()
                .filter(|snapshot| snapshot.ready_model_id.as_deref() == Some(requested_model))
                .and_then(|snapshot| snapshot.parallel_slots.as_ref().map(|s| s.admitted_slots))
                .unwrap_or(1);
            slots.len() < usize::from(admitted_slots.max(1)) && slots.find(request_id).is_none()
        }
        _ => false,
    };
    if !can_admit_concurrent_slot {
        let _send_outcome = start_sender.send(Err(GenerationStartError::CapacityUnavailable));
        tracing::error!(
            command = "Generate",
            "received generation command while active slots are full"
        );
        return None;
    }
    Some(start_sender)
}

/// Ensures the requested model is the loaded one: an unmapped model with no
/// worker is rejected, a policy-backed different model triggers a swap with
/// its bounded wait, and every rejection answers the start sender before the
/// `false` outcome. `Err` carries only the model-load timeout, the one
/// failure that escapes the request lifecycle.
async fn ensure_requested_model_loaded(
    worker_loop_state: &mut WorkerLoopState<'_>,
    requested_model: &str,
    model_policy_catalog: &Arc<HashMap<String, RuntimeModelPolicy>>,
) -> Result<ModelSelectionOutcome, WorkerControlError> {
    // REST validates model IDs, but direct WorkerHandle callers share this
    // boundary and therefore still need the empty-worker guard.
    let loaded_model_id = loaded_model_id(worker_loop_state.health_snapshot);
    if loaded_model_id.as_deref() == Some(requested_model) {
        return Ok(ModelSelectionOutcome::Proceed);
    }
    let requested_model_policy = model_policy_catalog.get(requested_model);
    if requested_model_policy.is_none() && loaded_model_id.is_none() {
        tracing::warn!(
            requested_model = %requested_model,
            loaded_model = ?loaded_model_id,
            "rejected generation for an unmapped model"
        );
        return Ok(ModelSelectionOutcome::Rejected(
            GenerationStartError::WorkerUnavailable,
        ));
    }
    let Some(model_policy) = requested_model_policy else {
        return Ok(ModelSelectionOutcome::Proceed);
    };
    let expected_configuration_generation =
        published_configuration_generation(worker_loop_state.health_snapshot);
    let expected_model_runtime_configuration = model_policy
        .worker_model_configuration
        .runtime_configuration();
    tracing::info!(
        requested_model = %requested_model,
        loaded_model = ?loaded_model_id,
        model_directory = %model_policy.model_directory.display(),
        "loading model to match request"
    );
    if let Err(swap_error) = worker_loop_state
        .worker_process
        .swap_model(
            model_policy.model_directory.to_string_lossy().into_owned(),
            model_policy.worker_model_configuration.clone(),
        )
        .await
    {
        tracing::error!(error = %swap_error, "SwapModel command failed");
        return Ok(ModelSelectionOutcome::SwapFailed(swap_error));
    }
    let model_swap_outcome = wait_for_model_swap_within_budget(
        worker_loop_state,
        expected_configuration_generation.as_deref(),
        &expected_model_runtime_configuration,
    )
    .await;
    let model_selection_outcome = model_selection_after_swap_wait(model_swap_outcome);
    if matches!(model_selection_outcome, ModelSelectionOutcome::Proceed) {
        tracing::info!(
            requested_model = %requested_model,
            "model swap completed successfully"
        );
    }
    Ok(model_selection_outcome)
}

/// Turns the end of the model-swap wait into what model selection answers: the
/// request goes on once the model is loaded, is rejected when the worker
/// refused the load, and treats any other wait failure as a failed swap.
fn model_selection_after_swap_wait(
    model_swap_outcome: Result<ModelSwapWaitOutcome, WorkerControlError>,
) -> ModelSelectionOutcome {
    match model_swap_outcome {
        Ok(ModelSwapWaitOutcome::Loaded) => ModelSelectionOutcome::Proceed,
        Ok(ModelSwapWaitOutcome::Rejected {
            model_load_failure_reason,
        }) => ModelSelectionOutcome::Rejected(GenerationStartError::ModelLoadFailed {
            model_load_failure_reason,
        }),
        Err(swap_error) => {
            tracing::error!(error = %swap_error, "model swap failed during wait for ModelSwapped");
            ModelSelectionOutcome::SwapFailed(swap_error)
        }
    }
}

/// Starts the generation on the worker process. The `Rejected` and
/// `Failed` outcomes carry what the caller answers and contains.
async fn start_worker_generation_or_reject(
    worker_loop_state: &mut WorkerLoopState<'_>,
    request_id: ipc_protocol::RequestId,
    generation_command: ipc_protocol::ChatGenerationCommand,
    chat_work: crate::worker::loop_types::ChatWork,
) -> WorkerStartDispatchOutcome {
    tracing::info!(
        request_id = request_id.value(),
        max_output_tokens = ?generation_command.settings.max_output_tokens,
        ?chat_work,
        "starting worker generation"
    );
    let dispatch_outcome = classify_worker_start_dispatch(
        dispatch_chat_work(
            worker_loop_state.worker_process,
            generation_command,
            chat_work,
        )
        .await,
    );
    if let WorkerStartDispatchOutcome::Rejected(GenerationStartError::RequestTooLarge {
        actual_ipc_message_bytes,
        maximum_ipc_message_bytes,
    }) = &dispatch_outcome
    {
        tracing::warn!(
            request_id = request_id.value(),
            actual_ipc_message_bytes,
            maximum_ipc_message_bytes,
            "rejected generation command that exceeds the IPC frame limit"
        );
    }
    dispatch_outcome
}

/// Sends the worker command the queued chat work asks for: a generation, or
/// a prompt-token count that runs only the generation preparation.
async fn dispatch_chat_work(
    worker_process: &mut crate::WorkerProcess,
    generation_command: ipc_protocol::ChatGenerationCommand,
    chat_work: crate::worker::loop_types::ChatWork,
) -> Result<(), WorkerControlError> {
    match chat_work {
        crate::worker::loop_types::ChatWork::Generate => {
            worker_process.start_generation(generation_command).await
        }
        crate::worker::loop_types::ChatWork::CountPromptTokens => {
            worker_process.count_chat_tokens(generation_command).await
        }
    }
}

/// Pure: assembles one running chat generation's state.
fn build_active_chat_generation(
    slot_permits: ChatSlotPermits,
    request_id: ipc_protocol::RequestId,
    request_max_output_tokens: Option<u16>,
    stream_event_sender: tokio::sync::mpsc::Sender<crate::ChatGenerationStreamEvent>,
    chat_work: crate::worker::loop_types::ChatWork,
) -> ActiveGeneration {
    ActiveGeneration {
        _active_generation_permit: slot_permits.active_generation_permit,
        _large_context_slot_permit: slot_permits.large_context_slot_permit,
        generated_token_count: 0,
        generation_started_at: None,
        generation_preparation_started_at: None,
        generation_preparation_elapsed_millis: None,
        first_decode_forward_elapsed_millis: None,
        time_to_first_output_millis: None,
        final_resident_expert_count: None,
        final_resident_expert_payload_bytes: None,
        latest_generation_progress_token_count: 0,
        max_output_tokens: request_max_output_tokens,
        next_sequence_number: 0,
        next_tool_call_index: 0,
        completed_tool_calls: Vec::new(),
        request_started_at: Instant::now(),
        preparation_stage_started_at: None,
        prefill_phase_started_at: None,
        prefill_work: Default::default(),
        maximum_mlx_peak_memory_bytes: None,
        last_mlx_active_memory_bytes: None,
        request_id,
        stream_event_sender,
        chat_work,
        drafting_statistics: None,
        is_cancelling: false,
    }
}

/// Pure: assembles the active-request state a running chat generation owns
/// for its whole lifetime.
#[cfg(test)]
fn assemble_active_chat_generation(
    active_generation_permit: tokio::sync::OwnedSemaphorePermit,
    request_id: ipc_protocol::RequestId,
    request_max_output_tokens: Option<u16>,
    stream_event_sender: tokio::sync::mpsc::Sender<crate::ChatGenerationStreamEvent>,
    chat_work: crate::worker::loop_types::ChatWork,
) -> ActiveWorkerRequest {
    ActiveWorkerRequest::Chat(ActiveChatSlots::solo(build_active_chat_generation(
        ChatSlotPermits {
            active_generation_permit,
            large_context_slot_permit: None,
        },
        request_id,
        request_max_output_tokens,
        stream_event_sender,
        chat_work,
    )))
}

#[cfg(test)]
#[path = "generate_tests.rs"]
mod generate_tests;
