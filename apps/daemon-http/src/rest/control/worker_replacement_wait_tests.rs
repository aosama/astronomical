use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::sync::Mutex as AsyncMutex;
use tokio::time::Instant;

use super::{
    NEURAL_ENGINE_COMPILE_WAIT_LIMIT, WORKER_TRANSITION_WAIT_LIMIT, WorkerStatusSource,
    lock_configuration_transition_once_worker_stops_transitioning,
};
use crate::WorkerHealthStatus;

/// A worker that reports one status for a set number of looks and then
/// settles on another status for good.
struct ScriptedWorkerStatus {
    initial_status: WorkerHealthStatus,
    initial_look_count: usize,
    settled_status: WorkerHealthStatus,
    compiling_neural_engine: bool,
    observed_look_count: AtomicUsize,
}

impl ScriptedWorkerStatus {
    fn settling_after(
        initial_status: WorkerHealthStatus,
        initial_look_count: usize,
        settled_status: WorkerHealthStatus,
    ) -> Self {
        Self {
            initial_status,
            initial_look_count,
            settled_status,
            compiling_neural_engine: false,
            observed_look_count: AtomicUsize::new(0),
        }
    }

    fn compiling_neural_engine_until(
        initial_look_count: usize,
        settled_status: WorkerHealthStatus,
    ) -> Self {
        Self {
            initial_status: WorkerHealthStatus::Loading,
            initial_look_count,
            settled_status,
            compiling_neural_engine: true,
            observed_look_count: AtomicUsize::new(0),
        }
    }

    fn observed_look_count(&self) -> usize {
        self.observed_look_count.load(Ordering::SeqCst)
    }
}

impl WorkerStatusSource for ScriptedWorkerStatus {
    fn worker_status(&self) -> WorkerHealthStatus {
        let earlier_look_count = self.observed_look_count.fetch_add(1, Ordering::SeqCst);
        if earlier_look_count < self.initial_look_count {
            self.initial_status
        } else {
            self.settled_status
        }
    }

    fn is_compiling_neural_engine(&self) -> bool {
        self.compiling_neural_engine
            && self.observed_look_count.load(Ordering::SeqCst) < self.initial_look_count
    }
}

async fn wait_for_transition_elapsed(worker_status: &ScriptedWorkerStatus) -> Duration {
    let configuration_transition_lock = AsyncMutex::new(());
    let wait_started_at = Instant::now();
    let _configuration_transition_guard =
        lock_configuration_transition_once_worker_stops_transitioning(
            worker_status,
            &configuration_transition_lock,
        )
        .await;
    wait_started_at.elapsed()
}

#[tokio::test(start_paused = true)]
async fn should_not_wait_when_the_worker_is_ready() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Ready,
        0,
        WorkerHealthStatus::Ready,
    );

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        Duration::ZERO
    );
    assert_eq!(worker_status.observed_look_count(), 1);
}

#[tokio::test(start_paused = true)]
async fn should_not_wait_for_a_worker_that_is_unavailable() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Unavailable,
        0,
        WorkerHealthStatus::Unavailable,
    );

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        Duration::ZERO
    );
}

#[tokio::test(start_paused = true)]
async fn should_wait_until_the_replacement_worker_is_ready() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Loading,
        30,
        WorkerHealthStatus::Ready,
    );

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        Duration::from_secs(3)
    );
    assert_eq!(worker_status.observed_look_count(), 31);
}

#[tokio::test(start_paused = true)]
async fn should_stop_waiting_as_soon_as_the_replacement_fails() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Loading,
        5,
        WorkerHealthStatus::Unavailable,
    );

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        Duration::from_millis(500)
    );
}

#[tokio::test(start_paused = true)]
async fn should_give_up_at_the_wait_limit_when_the_worker_never_stops_loading() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Loading,
        usize::MAX,
        WorkerHealthStatus::Ready,
    );

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        WORKER_TRANSITION_WAIT_LIMIT
    );
}

#[tokio::test(start_paused = true)]
async fn should_leave_the_lock_free_for_the_replacement_while_waiting() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Loading,
        usize::MAX,
        WorkerHealthStatus::Ready,
    );
    let configuration_transition_lock = AsyncMutex::new(());
    let waiting_request = lock_configuration_transition_once_worker_stops_transitioning(
        &worker_status,
        &configuration_transition_lock,
    );
    tokio::pin!(waiting_request);

    // One poll takes the request to its first sleep between looks.
    let first_look = tokio::time::timeout(Duration::from_millis(1), &mut waiting_request).await;

    assert!(first_look.is_err(), "the request must still be waiting");
    assert!(
        configuration_transition_lock.try_lock().is_ok(),
        "a waiting request must not hold the lock the replacement needs"
    );
}

#[tokio::test(start_paused = true)]
async fn should_wait_while_the_worker_is_unloading_a_model() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Unloading,
        10,
        WorkerHealthStatus::Ready,
    );

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        Duration::from_secs(1)
    );
    assert_eq!(worker_status.observed_look_count(), 11);
}

#[tokio::test(start_paused = true)]
async fn should_give_up_at_the_wait_limit_when_the_worker_never_stops_unloading() {
    let worker_status = ScriptedWorkerStatus::settling_after(
        WorkerHealthStatus::Unloading,
        usize::MAX,
        WorkerHealthStatus::Ready,
    );

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        WORKER_TRANSITION_WAIT_LIMIT
    );
}

#[tokio::test(start_paused = true)]
async fn should_wait_beyond_the_default_limit_while_compiling_neural_engine() {
    // 1_200 looks × 100ms = 120s (past the 75s non-ANE limit, inside the 315s ANE limit).
    let worker_status =
        ScriptedWorkerStatus::compiling_neural_engine_until(1_200, WorkerHealthStatus::Ready);

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        Duration::from_secs(120)
    );
}

#[tokio::test(start_paused = true)]
async fn should_give_up_at_the_neural_engine_limit_when_compile_never_finishes() {
    let worker_status =
        ScriptedWorkerStatus::compiling_neural_engine_until(usize::MAX, WorkerHealthStatus::Ready);

    assert_eq!(
        wait_for_transition_elapsed(&worker_status).await,
        NEURAL_ENGINE_COMPILE_WAIT_LIMIT
    );
}
