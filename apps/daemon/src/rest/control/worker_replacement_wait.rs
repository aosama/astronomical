//! Holds a generation request while the worker is being replaced.
//!
//! The daemon replaces its worker after a configuration reload that needs a
//! new process, an idle unload or a contained failure. The replacement takes
//! seconds, and a request that arrives inside it would otherwise be refused
//! with HTTP 503 although the very next attempt succeeds. Clients such as
//! coding agents surface that refusal as an error, so the request waits here
//! for the new worker instead.

use std::time::Duration;

use ipc_protocol::ModelLoadStage;
use tokio::sync::{Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard};
use tokio::time::Instant;

use crate::WorkerHealthStatus;
use crate::application::ApplicationState;

/// Longest a request waits for a transitioning worker before it is refused.
///
/// A replacement closes the old worker and then loads the model under the
/// worker's 60-second base load timeout, after which the status leaves
/// `Loading` or `Unloading` either way. The extra quarter covers closing the
/// old worker, so a request that is refused here was refused because the load
/// itself failed.
const WORKER_TRANSITION_WAIT_LIMIT: Duration = Duration::from_secs(75);

/// Longest a request waits when the transitioning worker is actively compiling
/// Core ML / Apple Neural Engine programs (5-minute worker ANE load cap plus
/// 15 seconds for replacement shutdown).
const NEURAL_ENGINE_COMPILE_WAIT_LIMIT: Duration = Duration::from_secs(315);

/// How often a waiting request looks at the worker again.
///
/// A replacement lasts seconds, so a tenth of a second adds no delay a person
/// would notice and keeps a waiting request from spinning on the status lock.
const WORKER_TRANSITION_RECHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Where a waiting request reads whether the worker is still transitioning.
trait WorkerStatusSource {
    /// The worker's availability as the worker loop last published it.
    fn worker_status(&self) -> WorkerHealthStatus;

    /// Whether the transitioning worker is currently compiling Neural Engine
    /// programs and therefore permitted the extended compile wait limit.
    fn is_compiling_neural_engine(&self) -> bool {
        false
    }
}

impl WorkerStatusSource for ApplicationState {
    fn worker_status(&self) -> WorkerHealthStatus {
        self.generation_executor.worker_health_snapshot().status
    }

    fn is_compiling_neural_engine(&self) -> bool {
        self.generation_executor
            .worker_health_snapshot()
            .model_load_in_flight
            .as_ref()
            .is_some_and(|load| load.stage == Some(ModelLoadStage::CompilingNeuralEngine))
    }
}

/// Waits for a generation start future while holding the configuration
/// transition guard only until the request owns its place in the worker queue.
pub(crate) async fn await_admitted_start<StartOutput>(
    configuration_transition_guard: AsyncMutexGuard<'_, ()>,
    mut admission_receiver: tokio::sync::oneshot::Receiver<()>,
    mut start_future: std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<StartOutput, crate::GenerationStartError>>
                + Send
                + '_,
        >,
    >,
) -> Result<StartOutput, crate::GenerationStartError> {
    tokio::select! {
        admission_result = &mut admission_receiver => {
            drop(configuration_transition_guard);
            match admission_result {
                Ok(()) => start_future.await,
                Err(_) => Err(crate::GenerationStartError::WorkerUnavailable),
            }
        }
        start_result = &mut start_future => {
            drop(configuration_transition_guard);
            start_result
        }
    }
}

/// Takes the application's configuration-transition lock for a generation
/// request, waiting first for a worker that is being replaced.
pub(crate) async fn lock_configuration_transition_for_generation(
    application_state: &ApplicationState,
) -> AsyncMutexGuard<'_, ()> {
    lock_configuration_transition_once_worker_stops_transitioning(
        application_state,
        &application_state.configuration_transition_lock,
    )
    .await
}

/// Takes the configuration-transition lock once the worker has stopped
/// transitioning, or once the wait limit has passed.
///
/// The lock is released between looks: a configuration change needs it to
/// finish the very replacement this request is waiting for. A worker that is
/// `Unavailable` returns at once, so a request for a worker that is not
/// coming back is refused immediately as before. The caller reads the status
/// again under the returned guard and refuses the request if it still is not
/// ready.
async fn lock_configuration_transition_once_worker_stops_transitioning<'transition>(
    worker_status_source: &impl WorkerStatusSource,
    configuration_transition_lock: &'transition AsyncMutex<()>,
) -> AsyncMutexGuard<'transition, ()> {
    let wait_started_at = Instant::now();
    let mut saw_neural_engine_compile = false;
    loop {
        let configuration_transition_guard = configuration_transition_lock.lock().await;
        if worker_status_source.is_compiling_neural_engine() {
            saw_neural_engine_compile = true;
        }
        let effective_wait_limit = if saw_neural_engine_compile {
            NEURAL_ENGINE_COMPILE_WAIT_LIMIT
        } else {
            WORKER_TRANSITION_WAIT_LIMIT
        };
        let is_worker_transitioning = worker_status_source.worker_status().is_transitioning();
        if !is_worker_transitioning || wait_started_at.elapsed() >= effective_wait_limit {
            return configuration_transition_guard;
        }
        drop(configuration_transition_guard);
        tokio::time::sleep(WORKER_TRANSITION_RECHECK_INTERVAL).await;
    }
}

#[cfg(test)]
#[path = "worker_replacement_wait_tests.rs"]
mod worker_replacement_wait_tests;
