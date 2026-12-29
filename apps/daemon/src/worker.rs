//! The main worker event loop: receives commands and events, coordinates
//! generation lifecycle, model swaps, memory limits, and idle telemetry.
//!
//! The loop owns one `WorkerProcess` and one optional `ActiveGeneration`.
//! Commands arrive through `WorkerLoopCommand`; events arrive through the
//! worker's IPC stream. Generation-scoped events must match the active
//! request or are treated as protocol violations.

pub(crate) mod admission;
pub(crate) mod commands;
pub(crate) mod control_error;
pub(crate) mod events;
pub(crate) mod generation;
pub(crate) mod handle;
pub(crate) mod health;
pub(crate) mod idle;
pub(crate) mod loop_types;
pub(crate) mod memory;
pub(crate) mod process;

use admission::{
    coresident_audio_admission, request_admission, request_kind_admission, request_start,
};
use commands::request_kind_command_arms;
pub(crate) use commands::{
    astro_ssd_prompt_cache_clear, command_arms, decisions_request, embeddings_request,
    image_request, model_unload_request, ngram_database, speech_request, transcription_request,
};
use events::{
    chat_event_handler, request_event_dispatch, single_shot_event, undelivered_training_result,
};
pub(crate) use events::{
    decisions_event, embeddings_event, event_handler, event_reaction, image_event, readiness_event,
    speech_event, transcription_event,
};
use idle::idle_iteration;
pub(crate) use idle::{idle_drain, idle_model_unload};

#[cfg(test)]
mod loop_types_tests;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use tokio::sync::{Semaphore, mpsc};
use tokio::time::{Instant, MissedTickBehavior, interval};

use crate::worker::command_arms::{WorkerLoopFlow, run_worker_iteration};
use crate::worker::health::publish_health;
use crate::worker::idle_model_unload::IdleModelUnloadClock;
use crate::worker::loop_types::{WorkerLoopCommand, WorkerLoopRuntime};
use crate::worker::process::failure_relaunch::ContainedFailureRelaunch;
use crate::worker::process::load_deadline::ModelLoadBudget;
use crate::{
    CompletionAttributionLog, GenerationPerformanceLog, ImageGenerationTimeouts,
    RuntimeModelPolicy, WorkerHealthSnapshot, WorkerHealthStatus, WorkerProcess,
};

// run_worker stays an imperative shell: it publishes the initial health state,
// moves the loop-carried locals into one owned WorkerLoopRuntime, and drives
// commands::command_arms::run_worker_iteration until an iteration reports Exit.
// Request admission, command dispatch, IPC event reactions, and idle maintenance
// live in the admission, commands, events, and idle submodules.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_worker(
    worker_process: WorkerProcess,
    mut command_receiver: mpsc::Receiver<WorkerLoopCommand>,
    health_snapshot: Arc<RwLock<WorkerHealthSnapshot>>,
    model_load_timeout: Duration,
    cancellation_acknowledgement_timeout: Duration,
    image_generation_timeouts: ImageGenerationTimeouts,
    performance_log: GenerationPerformanceLog,
    completion_log: CompletionAttributionLog,
    model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    active_generation_permits: Arc<Semaphore>,
    generation_queue_permits: Arc<Semaphore>,
    idle_model_unload_seconds: Arc<AtomicU64>,
    idle_clock_last_activity_millis: Arc<AtomicU64>,
    active_ngram_cancel: Arc<crate::worker::ngram_database::NgramCancelSignal>,
) {
    publish_health(
        &health_snapshot,
        WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Loading),
    );
    let startup_started_at = Instant::now();
    let startup_model_load_budget = ModelLoadBudget::start(startup_started_at, model_load_timeout);
    let mut runtime = WorkerLoopRuntime {
        worker_process,
        health_snapshot,
        is_ready: false,
        model_load_deadline: Some(startup_model_load_budget.next_deadline()),
        startup_model_load_budget: Some(startup_model_load_budget),
        active_generation: None,
        performance_log,
        completion_log,
        model_policy_catalog,
        pending_astro_ssd_prompt_cache_clear: None,
        active_generation_permits,
        generation_queue_permits,
        model_load_timeout,
        cancellation_acknowledgement_timeout,
        image_generation_timeouts,
        // Speech has no per-test override yet; its bounds are the product's.
        speech_timeouts: crate::SpeechTimeouts::DEFAULT,
        contained_failure_relaunch: ContainedFailureRelaunch::new(),
        idle_model_unload: IdleModelUnloadClock::new(
            idle_model_unload_seconds,
            idle_clock_last_activity_millis,
            Instant::now(),
        ),
        coresident_audio_tracker:
            coresident_audio_admission::CoresidentAudioAdmissionTracker::default(),
        active_ngram_cancel,
    };
    let mut idle_control_interval = interval(Duration::from_secs(1));
    idle_control_interval.set_missed_tick_behavior(MissedTickBehavior::Skip);

    loop {
        let iteration_flow = run_worker_iteration(
            &mut runtime,
            &mut command_receiver,
            &mut idle_control_interval,
        )
        .await;
        if iteration_flow == WorkerLoopFlow::Exit {
            return;
        }
    }
}
