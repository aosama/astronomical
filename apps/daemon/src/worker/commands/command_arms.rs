//! The worker loop's iteration frame and per-command glue, extracted from
//! `run_worker`.
//!
//! `run_worker`'s `tokio::select!` used to inline one large `match` over
//! `WorkerLoopCommand`, with each arm repeating the same four steps: the
//! readiness guard, the pending-memory-limit gate, delegation to the
//! modality handler, and failure containment. This module makes the
//! iteration frame and each arm a named unit, all taking the loop-carried
//! `WorkerLoopRuntime` by `&mut` so no unit needs a dozen individual
//! references.
//!
//! Every unit mirrors the inlined body it replaced expression-for-expression:
//! the same guards, the same call order, the same error strings and log
//! fields, and the same `is_ready = false` transitions.

use tokio::sync::mpsc;
use tokio::time::Interval;

use crate::serving::chat_generation_executor::{
    wait_for_any_chat_stream_disconnect, wait_for_deadline,
};
use crate::serving::decisions_executor::DecisionsResultSender;
use crate::worker::astro_ssd_prompt_cache_clear::handle_astro_ssd_prompt_cache_clear_command;
use crate::worker::event_reaction::{
    cancel_active_request, cancel_disconnected_request, fail_model_load_deadline,
    react_to_worker_event_outcome, send_single_shot_deadline_exceeded,
    send_stepped_deadline_exceeded,
};
use crate::worker::generation::generate::handle_generate_command;
use crate::worker::idle_drain::{
    wait_for_single_shot_execution_deadline, wait_for_stepped_request_deadline,
};
use crate::worker::idle_iteration::{
    drain_idle_work_before_waiting, idle_control_tick_conditions, run_idle_control_tick,
};
use crate::worker::image_request::{ImageAdmission, handle_generate_image_command};
use crate::worker::loop_types::{ActiveWorkerRequest, WorkerLoopCommand, WorkerLoopRuntime};
use crate::worker::memory::limit_update_command::apply_mlx_memory_limit_update;
use crate::worker::model_unload_request::handle_model_unload_command;
use crate::worker::process::containment::{close_worker_if_running, shutdown_worker};
use crate::worker::process::failure_relaunch::relaunch_contained_worker;
use crate::worker::process::replacement::WorkerReplacement;
use crate::worker::request_kind_command_arms::admit_request_kind_generation_command;
use crate::{
    ChatGenerationStreamEvent, EmbeddingsExecutionError, EmbeddingsOutput, GenerationStartError,
    ImageGenerationExecutionError, ImageGenerationOutput, WorkerControlError,
};

/// How the worker loop should proceed after one iteration or command arm.
///
/// `Continue` is the ordinary case — the arm handled the command and the loop
/// re-arms its `select!`. `Exit` is returned only when the loop must stop for
/// good: the command channel closed or the shutdown command arrived.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::worker) enum WorkerLoopFlow {
    Continue,
    Exit,
}

/// Per-iteration inputs for the worker loop's `select!`: one channel handle
/// per modality-aware branch (cloned from the active request), whether the
/// worker process is running, and whether a model is loaded.
pub(in crate::worker) struct WorkerLoopIterationInputs {
    pub chat_stream_event_senders: Vec<(
        ipc_protocol::RequestId,
        mpsc::Sender<ChatGenerationStreamEvent>,
    )>,
    pub image_result_sender:
        Option<mpsc::Sender<Result<ImageGenerationOutput, ImageGenerationExecutionError>>>,
    pub embeddings_result_sender:
        Option<mpsc::Sender<Result<EmbeddingsOutput, EmbeddingsExecutionError>>>,
    pub decisions_result_sender: Option<DecisionsResultSender>,
    pub speech_result_sender: Option<crate::serving::speech_executor::SpeechResultSender>,
    pub transcription_result_sender:
        Option<crate::serving::transcription_executor::TranscriptionResultSender>,
    pub is_worker_running: bool,
    pub has_loaded_model: bool,
}

/// Builds the per-iteration `select!` inputs after the idle-drain pass.
/// Mirrors the sender/flag extraction the loop used to inline: clone each
/// active request's channel, ask the process for liveness, and read the
/// loaded-model id out of the health snapshot.
pub(in crate::worker) fn prepare_worker_loop_iteration(
    runtime: &WorkerLoopRuntime,
) -> WorkerLoopIterationInputs {
    WorkerLoopIterationInputs {
        chat_stream_event_senders: runtime
            .active_generation
            .as_ref()
            .map_or_else(Vec::new, ActiveWorkerRequest::chat_stream_event_senders),
        image_result_sender: runtime
            .active_generation
            .as_ref()
            .and_then(ActiveWorkerRequest::image_result_sender),
        embeddings_result_sender: runtime
            .active_generation
            .as_ref()
            .and_then(ActiveWorkerRequest::embeddings_result_sender),
        decisions_result_sender: runtime
            .active_generation
            .as_ref()
            .and_then(ActiveWorkerRequest::decisions_result_sender),
        speech_result_sender: runtime
            .active_generation
            .as_ref()
            .and_then(ActiveWorkerRequest::speech_result_sender),
        transcription_result_sender: runtime
            .active_generation
            .as_ref()
            .and_then(ActiveWorkerRequest::transcription_result_sender),
        is_worker_running: runtime.worker_process.process_id().is_some(),
        has_loaded_model: runtime
            .health_snapshot
            .read()
            .ok()
            .is_some_and(|worker_health_snapshot| worker_health_snapshot.ready_model_id.is_some()),
    }
}

/// Waits for whichever modality channel belongs to the currently active request
/// to close (signalling HTTP client disconnect). For multi-slot chat, returns
/// the specific disconnected `RequestId`.
async fn wait_for_active_request_disconnect(
    active_request: &Option<ActiveWorkerRequest>,
    iteration_inputs: &WorkerLoopIterationInputs,
) -> Option<ipc_protocol::RequestId> {
    match active_request {
        Some(ActiveWorkerRequest::Chat(_)) => Some(
            wait_for_any_chat_stream_disconnect(&iteration_inputs.chat_stream_event_senders).await,
        ),
        Some(ActiveWorkerRequest::Image(_)) => {
            crate::serving::worker_request_executor::wait_for_image_disconnect(
                iteration_inputs.image_result_sender.clone(),
            )
            .await;
            None
        }
        Some(ActiveWorkerRequest::Embeddings(_)) => {
            crate::serving::embeddings_executor::wait_for_embeddings_disconnect(
                iteration_inputs.embeddings_result_sender.clone(),
            )
            .await;
            None
        }
        Some(ActiveWorkerRequest::Decisions(_)) => {
            crate::serving::decisions_executor::wait_for_decisions_disconnect(
                iteration_inputs.decisions_result_sender.clone(),
            )
            .await;
            None
        }
        Some(ActiveWorkerRequest::Speech(_)) => {
            crate::serving::speech_executor::wait_for_speech_disconnect(
                iteration_inputs.speech_result_sender.clone(),
            )
            .await;
            None
        }
        Some(ActiveWorkerRequest::Transcription(_)) => {
            crate::serving::transcription_executor::wait_for_transcription_disconnect(
                iteration_inputs.transcription_result_sender.clone(),
            )
            .await;
            None
        }
        None => std::future::pending::<Option<ipc_protocol::RequestId>>().await,
    }
}

/// Runs one iteration of the worker event loop: the idle-drain pass, the
/// per-iteration channel extraction, and the `select!` whose command branch
/// dispatches through `handle_worker_loop_command` and whose event branches
/// delegate to `event_reaction`. Returns `Exit` only when the loop must stop
/// (command channel closed or shutdown handled).
pub(in crate::worker) async fn run_worker_iteration(
    runtime: &mut WorkerLoopRuntime,
    command_receiver: &mut mpsc::Receiver<WorkerLoopCommand>,
    idle_control_interval: &mut Interval,
) -> WorkerLoopFlow {
    drain_idle_work_before_waiting(runtime).await;
    // Read before the select waits: the request's final event can arrive long
    // after this point, and the clock must restart when it does, not before.
    let was_serving_a_request = runtime.active_generation.is_some();
    let iteration_inputs = prepare_worker_loop_iteration(runtime);
    let is_worker_running = iteration_inputs.is_worker_running;
    let has_loaded_model = iteration_inputs.has_loaded_model;
    observe_worker_for_contained_failure_relaunch(runtime, is_worker_running);
    let contained_failure_relaunch_deadline =
        runtime.contained_failure_relaunch.relaunch_deadline();
    let is_idle_control_tick_due =
        idle_control_tick_conditions(runtime, is_worker_running, has_loaded_model).are_met();

    tokio::select! {
        received_command = command_receiver.recv() => {
            let command_flow =
                handle_received_worker_command(runtime, is_worker_running, received_command).await;
            if command_flow == WorkerLoopFlow::Exit {
                return WorkerLoopFlow::Exit;
            }
        }
        worker_event_outcome = runtime.worker_process.next_event(), if is_worker_running => {
            react_to_worker_event_outcome(runtime, worker_event_outcome).await;
        }
        () = wait_for_deadline(runtime.model_load_deadline), if is_worker_running && !runtime.is_ready => {
            fail_model_load_deadline(runtime).await;
        }
        disconnected_chat_request_id = wait_for_active_request_disconnect(&runtime.active_generation, &iteration_inputs),
            if runtime.active_generation.is_some() => {
            cancel_disconnected_request(runtime, disconnected_chat_request_id).await;
        }
        () = wait_for_single_shot_execution_deadline(&runtime.active_generation),
            if matches!(
                runtime.active_generation,
                Some(
                    ActiveWorkerRequest::Embeddings(_)
                        | ActiveWorkerRequest::Decisions(_)
                        | ActiveWorkerRequest::Transcription(_)
                )
            ) => {
            send_single_shot_deadline_exceeded(&runtime.active_generation);
            cancel_active_request(runtime).await;
        }
        () = wait_for_stepped_request_deadline(&runtime.active_generation),
            if matches!(runtime.active_generation, Some(ActiveWorkerRequest::Image(_) | ActiveWorkerRequest::Speech(_))) => {
            send_stepped_deadline_exceeded(&runtime.active_generation);
            cancel_active_request(runtime).await;
        }
        () = wait_for_deadline(contained_failure_relaunch_deadline),
            if !is_worker_running && contained_failure_relaunch_deadline.is_some() => {
            relaunch_contained_worker(runtime).await;
        }
        _ = idle_control_interval.tick(), if is_idle_control_tick_due => {
            run_idle_control_tick(runtime, has_loaded_model).await;
        }
    }
    runtime
        .idle_model_unload
        .observe_iteration_end(was_serving_a_request, tokio::time::Instant::now());
    WorkerLoopFlow::Continue
}

/// Dispatches the command the loop received. A closed command channel means
/// nobody can send commands any more, so the worker process is closed and
/// the loop exits.
async fn handle_received_worker_command(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
    received_command: Option<WorkerLoopCommand>,
) -> WorkerLoopFlow {
    let Some(worker_loop_command) = received_command else {
        close_worker_if_running(&mut runtime.worker_process).await;
        return WorkerLoopFlow::Exit;
    };
    handle_worker_loop_command(runtime, is_worker_running, worker_loop_command).await
}

/// Hands the relaunch schedule the worker's liveness and health status, read
/// after the idle-drain pass so a containment that pass performed is seen in
/// the same iteration.
fn observe_worker_for_contained_failure_relaunch(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
) {
    let worker_health_status = match runtime.health_snapshot.read() {
        Ok(worker_health_snapshot) => Some(worker_health_snapshot.status),
        Err(_poisoned_health_lock) => None,
    };
    runtime.contained_failure_relaunch.observe_worker(
        is_worker_running,
        worker_health_status,
        tokio::time::Instant::now(),
    );
}

/// Dispatches one worker-loop command to the matching arm unit. The `match`
/// here is the only place that knows which arm handles which variant; the arms
/// themselves are the behavior. Each arm receives the whole command and
/// destructures it internally, which keeps this dispatch one line per variant.
pub(in crate::worker) async fn handle_worker_loop_command(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
    worker_loop_command: WorkerLoopCommand,
) -> WorkerLoopFlow {
    match worker_loop_command {
        routed_command @ WorkerLoopCommand::Generate { .. } => {
            admit_chat_generation_command(runtime, is_worker_running, routed_command).await;
            WorkerLoopFlow::Continue
        }
        routed_command @ WorkerLoopCommand::GenerateImage { .. } => {
            admit_image_generation_command(runtime, is_worker_running, routed_command).await;
            WorkerLoopFlow::Continue
        }
        routed_command @ (WorkerLoopCommand::GenerateEmbeddings { .. }
        | WorkerLoopCommand::GenerateDecisions { .. }
        | WorkerLoopCommand::GenerateSpeech { .. }
        | WorkerLoopCommand::TranscribeAudio { .. }) => {
            admit_request_kind_generation_command(runtime, is_worker_running, routed_command).await;
            WorkerLoopFlow::Continue
        }
        routed_command @ WorkerLoopCommand::Shutdown { .. } => {
            handle_shutdown_command(runtime, routed_command).await
        }
        routed_command @ WorkerLoopCommand::RestartWorker { .. } => {
            execute_worker_replacement(runtime, routed_command).await;
            WorkerLoopFlow::Continue
        }
        routed_command @ WorkerLoopCommand::UpdateMlxMemoryLimit { .. } => {
            apply_mlx_memory_limit_update(runtime, routed_command).await;
            WorkerLoopFlow::Continue
        }
        routed_command @ WorkerLoopCommand::UpdateModelPolicyCatalog { .. } => {
            replace_model_policy_catalog(runtime, routed_command);
            WorkerLoopFlow::Continue
        }
        routed_command @ (WorkerLoopCommand::ClearAstroSsdPromptCache { .. }
        | WorkerLoopCommand::UnloadModel { .. }
        | WorkerLoopCommand::WarmZeroGpuModels { .. }
        | WorkerLoopCommand::CancelActiveRequest { .. }
        | WorkerLoopCommand::NgramDatabase { .. }) => {
            handle_memory_or_warm_command(runtime, is_worker_running, routed_command).await;
            WorkerLoopFlow::Continue
        }
    }
}

/// The readiness guard shared by every generation arm: a worker that is
/// not ready, or not running, rejects the request with
/// `WorkerUnavailable` and the arm stops before any admission work.
pub(in crate::worker) fn reject_unavailable_worker(
    is_ready: bool,
    is_worker_running: bool,
) -> bool {
    !is_ready || !is_worker_running
}

/// Handles a chat generation command: readiness guard, delegation to the chat
/// handler, and failure containment. Returns early when the guard rejects the
/// request.
async fn admit_chat_generation_command(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
    routed_command: WorkerLoopCommand,
) {
    // The dispatch match routes only Generate commands here; the let-else
    // keeps that contract total without a catch-all arm.
    let WorkerLoopCommand::Generate {
        active_generation_permit,
        queued_chat_request,
        start_sender,
        stream_event_sender,
    } = routed_command
    else {
        return;
    };
    if reject_unavailable_worker(runtime.is_ready, is_worker_running) {
        let _send_outcome = start_sender.send(Err(GenerationStartError::WorkerUnavailable));
        return;
    }
    let mut worker_loop_state = crate::worker::loop_types::worker_loop_state!(runtime);
    if let Err(control_error) = handle_generate_command(
        &mut worker_loop_state,
        active_generation_permit,
        queued_chat_request,
        start_sender,
        stream_event_sender,
        &runtime.model_policy_catalog,
        runtime.cancellation_acknowledgement_timeout,
    )
    .await
    {
        runtime
            .contain_failure_and_mark_unready(control_error)
            .await;
    }
}

/// Handles an image generation command. Mirrors the inlined `GenerateImage`
/// arm, including the admission metadata (`admitted_at`, `queue_wait_elapsed`)
/// the image handler records.
async fn admit_image_generation_command(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
    routed_command: WorkerLoopCommand,
) {
    let WorkerLoopCommand::GenerateImage {
        active_generation_permit,
        generation_command,
        start_sender,
        image_result_sender,
        admitted_at,
        queue_wait_elapsed,
    } = routed_command
    else {
        return;
    };
    if reject_unavailable_worker(runtime.is_ready, is_worker_running) {
        let _send_outcome = start_sender.send(Err(GenerationStartError::WorkerUnavailable));
        return;
    }
    let mut worker_loop_state = crate::worker::loop_types::worker_loop_state!(runtime);
    if let Err(control_error) = handle_generate_image_command(
        &mut worker_loop_state,
        ImageAdmission {
            active_generation_permit,
            generation_command,
            start_sender,
            image_result_sender,
            admitted_at,
            queue_wait_elapsed,
        },
        &runtime.model_policy_catalog,
        runtime.cancellation_acknowledgement_timeout,
        runtime.image_generation_timeouts,
    )
    .await
    {
        runtime
            .contain_failure_and_mark_unready(control_error)
            .await;
    }
}

/// Handles the shutdown command: shuts the worker down and reports the
/// outcome, then leaves the loop.
async fn handle_shutdown_command(
    runtime: &mut WorkerLoopRuntime,
    routed_command: WorkerLoopCommand,
) -> WorkerLoopFlow {
    let WorkerLoopCommand::Shutdown { shutdown_sender } = routed_command else {
        return WorkerLoopFlow::Continue;
    };
    let shutdown_outcome = shutdown_worker(
        &mut runtime.worker_process,
        &runtime.health_snapshot,
        &mut runtime.active_generation,
    )
    .await;
    let _send_outcome = shutdown_sender.send(shutdown_outcome);
    WorkerLoopFlow::Exit
}

/// The shared guard for both worker-replacement commands: a busy active
/// generation rejects with `GenerationBusy`; an idle-but-unready worker
/// rejects with `MissingActiveWorker`; otherwise the replacement proceeds.
/// The two replacement arms used to repeat these two `if` blocks verbatim.
pub(in crate::worker) fn reject_worker_replacement_request(
    active_generation_is_busy: bool,
    is_ready: bool,
) -> Option<WorkerControlError> {
    if active_generation_is_busy {
        Some(WorkerControlError::GenerationBusy)
    } else if !is_ready {
        Some(WorkerControlError::MissingActiveWorker)
    } else {
        None
    }
}

/// Runs a `WorkerReplacement` and reports its result. Mirrors the inlined
/// `RestartWorker` arm.
async fn execute_worker_replacement(
    runtime: &mut WorkerLoopRuntime,
    routed_command: WorkerLoopCommand,
) {
    let WorkerLoopCommand::RestartWorker {
        worker_executable_path,
        model_policy_catalog: replacement_model_policy_catalog,
        worker_startup_configuration,
        expected_configuration_generation,
        restart_sender,
    } = routed_command
    else {
        return;
    };
    if let Some(control_error) =
        reject_worker_replacement_request(runtime.active_generation.is_some(), runtime.is_ready)
    {
        let _send_outcome = restart_sender.send(Err(control_error));
        return;
    }
    let replacement_result = {
        let mut worker_loop_state = crate::worker::loop_types::worker_loop_state!(runtime);
        WorkerReplacement::new(
            worker_executable_path,
            replacement_model_policy_catalog,
            worker_startup_configuration,
            expected_configuration_generation,
            runtime.model_load_timeout,
        )
        .execute(&mut worker_loop_state, &mut runtime.model_policy_catalog)
        .await
    };
    // A replacement can come back with a model loaded; restarting the idle
    // clock keeps the next idle check from unloading it straight away.
    runtime
        .idle_model_unload
        .record_activity(tokio::time::Instant::now());
    if replacement_result.is_ok() {
        runtime.requeue_zero_gpu_warm_targets_if_any().await;
    }
    let _send_outcome = restart_sender.send(replacement_result);
}

/// Replaces the active model-policy catalog and reports success. Mirrors the
/// inlined `UpdateModelPolicyCatalog` arm.
fn replace_model_policy_catalog(
    runtime: &mut WorkerLoopRuntime,
    routed_command: WorkerLoopCommand,
) {
    let WorkerLoopCommand::UpdateModelPolicyCatalog {
        model_policy_catalog: replacement_model_policy_catalog,
        update_sender,
    } = routed_command
    else {
        return;
    };
    runtime.model_policy_catalog = replacement_model_policy_catalog;
    let _send_outcome = update_sender.send(Ok(()));
}

/// Handles `ClearAstroSsdPromptCache`, `UnloadModel`, and `WarmZeroGpuModels`
/// through one dispatch arm so `handle_worker_loop_command` stays flat.
async fn handle_memory_or_warm_command(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
    routed_command: WorkerLoopCommand,
) {
    match routed_command {
        WorkerLoopCommand::UnloadModel { .. } => {
            handle_model_unload_command(runtime, routed_command).await;
        }
        WorkerLoopCommand::WarmZeroGpuModels {
            targets,
            accepted_sender,
        } => {
            let accepted = forward_warm_zero_gpu_models(runtime, is_worker_running, targets).await;
            let _ = accepted_sender.send(accepted);
        }
        WorkerLoopCommand::CancelActiveRequest { reply_sender } => {
            let had_active = runtime.active_generation.is_some();
            if had_active {
                cancel_active_request(runtime).await;
            }
            let _ = reply_sender.send(had_active);
        }
        routed_ngram @ WorkerLoopCommand::NgramDatabase { .. } => {
            crate::worker::ngram_database::handle_ngram_database_command(
                runtime,
                is_worker_running,
                routed_ngram,
            )
            .await;
        }
        other => {
            clear_astro_ssd_prompt_cache(runtime, other).await;
        }
    }
}

/// Returns `true` whenever a live worker subprocess exists and at least one
/// zero-GPU target is requested, even before `WorkerEvent::Idle` arrives back
/// on stdout, because `InitializeWorker` was already written to stdin during
/// `WorkerProcess::launch`.
pub(in crate::worker) const fn can_queue_warm_zero_gpu_models(
    is_worker_running: bool,
    target_count: usize,
) -> bool {
    is_worker_running && target_count > 0
}

/// Delegates an astro SSD prompt cache clear to its handler with the loop's shared
/// mutation surface. Mirrors the inlined `ClearAstroSsdPromptCache` arm.
async fn clear_astro_ssd_prompt_cache(
    runtime: &mut WorkerLoopRuntime,
    routed_command: WorkerLoopCommand,
) {
    let WorkerLoopCommand::ClearAstroSsdPromptCache {
        model_id,
        clear_sender,
    } = routed_command
    else {
        return;
    };
    let mut worker_loop_state = crate::worker::loop_types::worker_loop_state!(runtime);
    handle_astro_ssd_prompt_cache_clear_command(
        model_id,
        clear_sender,
        &mut runtime.pending_astro_ssd_prompt_cache_clear,
        &mut worker_loop_state,
        &runtime.active_generation_permits,
        &runtime.generation_queue_permits,
    )
    .await;
}

async fn forward_warm_zero_gpu_models(
    runtime: &mut WorkerLoopRuntime,
    is_worker_running: bool,
    targets: Vec<ipc_protocol::ZeroGpuWarmTarget>,
) -> bool {
    if !targets.is_empty() {
        runtime.retained_zero_gpu_warm_targets.clone_from(&targets);
    }
    if !can_queue_warm_zero_gpu_models(is_worker_running, targets.len()) {
        return false;
    }
    runtime
        .worker_process
        .warm_zero_gpu_models(targets)
        .await
        .is_ok()
}
