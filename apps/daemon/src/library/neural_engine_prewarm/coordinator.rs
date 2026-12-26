//! Background upkeep loop that pre-specializes installed `bonsai_ane` bundles
//! via the same `astronomical-inference-worker` binary after download
//! publication, folder discovery, and macOS OS updates.

use std::collections::BTreeSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use thiserror::Error;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::{Notify, watch};

use super::os_build::current_macos_build_version;
use super::stamp_store::{
    NeuralEnginePrewarmStamp, NeuralEnginePrewarmStampStore, canonical_path_key,
    compute_manifest_sha256,
};
use super::worker_signing_identity::resolve_worker_signing_identity;
use crate::library::model_updates::store::current_unix_millis;
use crate::{
    ChatGenerationExecutor, ResolvedRuntimeConfig, WorkerActivity, WorkerHandle,
    WorkerHealthSnapshot,
};

/// Must stay identical to `PREWARM_NEURAL_ENGINE_FLAG` in
/// `apps/inference-worker/src/worker_arguments.rs`.
const PREWARM_NEURAL_ENGINE_FLAG: &str = "--prewarm-neural-engine";
const SKIPPED_OVER_BUDGET_EXIT_STATUS_CODE: i32 = 3;
/// Generous ceiling for a cold background prewarm pass (8K + 16K + 32K context
/// tiers and vision buckets) on slower Apple Silicon Macs before a wedged
/// helper is terminated.
const PREWARM_SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(1_200);
/// Wait interval before retrying a model that was actively loading or serving
/// when the background pass inspected it.
const ACTIVE_MODEL_DEFER_INTERVAL: Duration = Duration::from_secs(5);
/// How often an active background prewarm checks whether a live user request
/// started so it can yield `ANECompilerService` immediately.
const PREWARM_YIELD_POLL_INTERVAL: Duration = Duration::from_millis(150);
const MAX_CAPTURED_STDERR_BYTES: usize = 4_096;

/// Live dependencies for the background Neural Engine pre-specialization loop.
pub struct NeuralEnginePrewarmTarget {
    pub reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    pub worker_handle: WorkerHandle,
    pub state_directory: PathBuf,
    pub wakeup_notify: Arc<Notify>,
    pub in_flight_model_id: Arc<RwLock<Option<String>>>,
    pub shutdown_receiver: watch::Receiver<bool>,
}

struct ActivePrewarmGuard<'slot> {
    slot: &'slot RwLock<Option<String>>,
}

impl<'slot> ActivePrewarmGuard<'slot> {
    fn enter(slot: &'slot RwLock<Option<String>>, model_id: &str) -> Self {
        if let Ok(mut guard) = slot.write() {
            *guard = Some(model_id.to_owned());
        }
        Self { slot }
    }
}

impl Drop for ActivePrewarmGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.write() {
            *guard = None;
        }
    }
}

#[derive(Debug, Error)]
pub(super) enum NeuralEnginePrewarmError {
    #[error("background Neural Engine prewarm cancelled by daemon shutdown")]
    ShutdownRequested,
    #[error("background Neural Engine prewarm yielded to a live worker request")]
    YieldedToLiveRequest,
    #[error("bundle exceeds macOS aned on-disk cache budget; served via live worker parking")]
    SkippedOverDiskCacheBudget,
    #[error("failed to launch inference worker for Neural Engine prewarm: {0}")]
    LaunchFailed(std::io::Error),
    #[error("Neural Engine prewarm timed out after {timeout_seconds}s")]
    TimedOut { timeout_seconds: u64 },
    #[error("Neural Engine prewarm exited with status {exit_status}: {stderr_tail}")]
    SubprocessFailed {
        exit_status: String,
        stderr_tail: String,
    },
}

type PrewarmFuture =
    Pin<Box<dyn Future<Output = Result<(), NeuralEnginePrewarmError>> + Send + 'static>>;

pub(super) trait NeuralEnginePrewarmRunner: Send + Sync {
    fn prewarm_model(
        &self,
        worker_executable_path: PathBuf,
        model_directory: PathBuf,
        worker_handle: WorkerHandle,
        shutdown_receiver: watch::Receiver<bool>,
    ) -> PrewarmFuture;

    /// Returns the macOS code-signing identity governing `coreml_model_cache`
    /// and `aned` for `worker_executable_path`, or `None` when unavailable.
    fn worker_signing_identity(&self, _worker_executable_path: &Path) -> Option<String> {
        None
    }
}

/// Runs `astronomical-inference-worker --prewarm-neural-engine <model_dir>`
/// using the exact worker executable path so macOS resolves the same app
/// bundle identifier and shares `coreml_model_cache` with live serving.
struct WorkerBinaryPrewarmRunner;

impl NeuralEnginePrewarmRunner for WorkerBinaryPrewarmRunner {
    fn prewarm_model(
        &self,
        worker_executable_path: PathBuf,
        model_directory: PathBuf,
        worker_handle: WorkerHandle,
        shutdown_receiver: watch::Receiver<bool>,
    ) -> PrewarmFuture {
        Box::pin(run_worker_prewarm_subprocess(
            worker_executable_path,
            model_directory,
            worker_handle,
            shutdown_receiver,
            PREWARM_SUBPROCESS_TIMEOUT,
        ))
    }

    fn worker_signing_identity(&self, worker_executable_path: &Path) -> Option<String> {
        resolve_worker_signing_identity(worker_executable_path)
    }
}

/// Runs beside serving until daemon shutdown, keeping every installed
/// `bonsai_ane` model pre-specialized for the current macOS build version.
pub async fn keep_neural_engine_models_prewarmed(target: NeuralEnginePrewarmTarget) {
    let Some(os_build_version) = current_macos_build_version() else {
        tracing::debug!("skipping background Neural Engine pre-specialization on non-macOS host");
        return;
    };
    let stamp_store = NeuralEnginePrewarmStampStore::in_state_directory(&target.state_directory);
    run_prewarm_coordinator(
        target.reloadable_config,
        target.worker_handle,
        stamp_store,
        os_build_version,
        target.wakeup_notify,
        target.in_flight_model_id,
        target.shutdown_receiver,
        Arc::new(WorkerBinaryPrewarmRunner),
        ACTIVE_MODEL_DEFER_INTERVAL,
    )
    .await;
}

#[derive(Clone, Debug)]
struct DiscoveredAneCandidate {
    model_id: String,
    model_directory: PathBuf,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_prewarm_coordinator(
    reloadable_config: Arc<RwLock<ResolvedRuntimeConfig>>,
    worker_handle: WorkerHandle,
    stamp_store: NeuralEnginePrewarmStampStore,
    os_build_version: String,
    wakeup_notify: Arc<Notify>,
    in_flight_model_id: Arc<RwLock<Option<String>>>,
    mut shutdown_receiver: watch::Receiver<bool>,
    runner: Arc<dyn NeuralEnginePrewarmRunner>,
    defer_interval: Duration,
) {
    let mut failed_attempts: BTreeSet<(String, String)> = BTreeSet::new();
    loop {
        if *shutdown_receiver.borrow() {
            return;
        }
        let deferred_any = run_single_prewarm_pass(
            &reloadable_config,
            &worker_handle,
            &stamp_store,
            &os_build_version,
            &in_flight_model_id,
            &mut shutdown_receiver,
            &runner,
            &mut failed_attempts,
        )
        .await;
        if *shutdown_receiver.borrow() {
            return;
        }
        if !wait_for_next_pass(
            &wakeup_notify,
            &mut shutdown_receiver,
            deferred_any,
            defer_interval,
        )
        .await
        {
            return;
        }
    }
}

struct PrewarmPassContext<'pass> {
    worker_executable_path: &'pass Path,
    worker_executable_identity: &'pass str,
    worker_signing_identity: Option<&'pass str>,
    worker_handle: &'pass WorkerHandle,
    ane_candidate_ids: &'pass BTreeSet<String>,
    stamp_store: &'pass NeuralEnginePrewarmStampStore,
    os_build_version: &'pass str,
    in_flight_model_id: &'pass RwLock<Option<String>>,
    runner: &'pass Arc<dyn NeuralEnginePrewarmRunner>,
    failed_attempts: &'pass mut BTreeSet<(String, String)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CandidatePrewarmStatus {
    Handled,
    Deferred,
    ShutdownRequested,
}

#[allow(clippy::too_many_arguments)]
async fn run_single_prewarm_pass(
    reloadable_config: &Arc<RwLock<ResolvedRuntimeConfig>>,
    worker_handle: &WorkerHandle,
    stamp_store: &NeuralEnginePrewarmStampStore,
    os_build_version: &str,
    in_flight_model_id: &Arc<RwLock<Option<String>>>,
    shutdown_receiver: &mut watch::Receiver<bool>,
    runner: &Arc<dyn NeuralEnginePrewarmRunner>,
    failed_attempts: &mut BTreeSet<(String, String)>,
) -> bool {
    let Some((worker_executable_path, candidates, warm_targets)) =
        snapshot_ane_candidates(reloadable_config)
    else {
        return false;
    };
    prune_removed_stamps(stamp_store, &candidates);
    // When a live serving worker is ready, warm and park all eligible zero-GPU
    // Neural Engine models directly inside its `ParkedZeroGpuRuntime` pool so
    // switching across 2B, 4B, and 9B takes `< 2 ms` without subprocess contention.
    if !warm_targets.is_empty() && worker_handle.warm_zero_gpu_models(warm_targets).await {
        return false;
    }
    let ane_candidate_ids: BTreeSet<String> = candidates
        .iter()
        .map(|candidate| candidate.model_id.clone())
        .collect();
    let worker_executable_identity = canonical_path_key(&worker_executable_path);
    let worker_signing_identity = runner.worker_signing_identity(&worker_executable_path);
    let mut pass_context = PrewarmPassContext {
        worker_executable_path: &worker_executable_path,
        worker_executable_identity: &worker_executable_identity,
        worker_signing_identity: worker_signing_identity.as_deref(),
        worker_handle,
        ane_candidate_ids: &ane_candidate_ids,
        stamp_store,
        os_build_version,
        in_flight_model_id,
        runner,
        failed_attempts,
    };
    let mut deferred_any = false;
    for candidate in candidates {
        if *shutdown_receiver.borrow() {
            return false;
        }
        match prewarm_candidate_if_needed(&mut pass_context, &candidate, shutdown_receiver).await {
            CandidatePrewarmStatus::Handled => {}
            CandidatePrewarmStatus::Deferred => deferred_any = true,
            CandidatePrewarmStatus::ShutdownRequested => return false,
        }
    }
    deferred_any
}

async fn prewarm_candidate_if_needed(
    pass_context: &mut PrewarmPassContext<'_>,
    candidate: &DiscoveredAneCandidate,
    shutdown_receiver: &watch::Receiver<bool>,
) -> CandidatePrewarmStatus {
    let model_key = canonical_path_key(&candidate.model_directory);
    let Ok(manifest_sha256) = compute_manifest_sha256(&candidate.model_directory) else {
        return CandidatePrewarmStatus::Handled;
    };
    let expected_stamp = NeuralEnginePrewarmStamp {
        os_build_version: pass_context.os_build_version.to_owned(),
        manifest_sha256: manifest_sha256.clone(),
        worker_executable_path: pass_context.worker_executable_identity.to_owned(),
        worker_signing_identity: pass_context.worker_signing_identity.map(str::to_owned),
        prewarm_max_context_tier: config::BONSAI_ANE_DEFAULT_PREWARM_MAX_CONTEXT_TIER,
        completed_at_unix_millis: 0,
    };
    if pass_context
        .stamp_store
        .is_stamped_current(&model_key, &expected_stamp)
        || pass_context
            .failed_attempts
            .contains(&(model_key.clone(), manifest_sha256.clone()))
    {
        return CandidatePrewarmStatus::Handled;
    }
    let health_snapshot = pass_context.worker_handle.worker_health_snapshot();
    if should_defer_for_active_worker(&health_snapshot, pass_context.ane_candidate_ids) {
        return CandidatePrewarmStatus::Deferred;
    }
    let started_at = Instant::now();
    tracing::info!(
        model_id = %candidate.model_id,
        os_build_version = pass_context.os_build_version,
        prewarm_max_context_tier = expected_stamp.prewarm_max_context_tier,
        "starting background Neural Engine pre-specialization"
    );
    let prewarm_outcome = {
        let _active_guard =
            ActivePrewarmGuard::enter(pass_context.in_flight_model_id, &candidate.model_id);
        pass_context
            .runner
            .prewarm_model(
                pass_context.worker_executable_path.to_path_buf(),
                candidate.model_directory.clone(),
                pass_context.worker_handle.clone(),
                shutdown_receiver.clone(),
            )
            .await
    };
    record_prewarm_outcome(
        pass_context,
        candidate,
        model_key,
        expected_stamp,
        started_at,
        prewarm_outcome,
    )
}

fn record_prewarm_outcome(
    pass_context: &mut PrewarmPassContext<'_>,
    candidate: &DiscoveredAneCandidate,
    model_key: String,
    expected_stamp: NeuralEnginePrewarmStamp,
    started_at: Instant,
    prewarm_outcome: Result<(), NeuralEnginePrewarmError>,
) -> CandidatePrewarmStatus {
    match prewarm_outcome {
        Ok(()) => {
            let prewarm_max_context_tier = expected_stamp.prewarm_max_context_tier;
            let completed_stamp = NeuralEnginePrewarmStamp {
                completed_at_unix_millis: current_unix_millis(),
                ..expected_stamp
            };
            if let Err(stamp_error) = pass_context
                .stamp_store
                .record_completed(model_key, completed_stamp)
            {
                tracing::warn!(
                    model_id = %candidate.model_id,
                    error = %stamp_error,
                    "could not persist Neural Engine prewarm stamp"
                );
            }
            tracing::info!(
                model_id = %candidate.model_id,
                os_build_version = pass_context.os_build_version,
                prewarm_max_context_tier,
                elapsed_millis = started_at.elapsed().as_millis(),
                "completed background Neural Engine pre-specialization"
            );
            CandidatePrewarmStatus::Handled
        }
        Err(NeuralEnginePrewarmError::ShutdownRequested) => {
            CandidatePrewarmStatus::ShutdownRequested
        }
        Err(NeuralEnginePrewarmError::YieldedToLiveRequest) => {
            tracing::info!(
                model_id = %candidate.model_id,
                elapsed_millis = started_at.elapsed().as_millis(),
                "paused background Neural Engine pre-specialization to yield to live request"
            );
            CandidatePrewarmStatus::Deferred
        }
        Err(NeuralEnginePrewarmError::SkippedOverDiskCacheBudget) => {
            tracing::info!(
                model_id = %candidate.model_id,
                "skipped standalone on-disk Neural Engine prewarm because bundle exceeds aned disk-cache ceiling"
            );
            CandidatePrewarmStatus::Handled
        }
        Err(prewarm_error) => {
            pass_context
                .failed_attempts
                .insert((model_key, expected_stamp.manifest_sha256));
            tracing::warn!(
                model_id = %candidate.model_id,
                error = %prewarm_error,
                "background Neural Engine pre-specialization failed; will retry after next update"
            );
            CandidatePrewarmStatus::Handled
        }
    }
}

async fn wait_for_next_pass(
    wakeup_notify: &Notify,
    shutdown_receiver: &mut watch::Receiver<bool>,
    deferred_any: bool,
    defer_interval: Duration,
) -> bool {
    if deferred_any {
        tokio::select! {
            () = wakeup_notify.notified() => true,
            () = tokio::time::sleep(defer_interval) => true,
            changed = shutdown_receiver.changed() => changed.is_ok() && !*shutdown_receiver.borrow(),
        }
    } else {
        tokio::select! {
            () = wakeup_notify.notified() => true,
            changed = shutdown_receiver.changed() => changed.is_ok() && !*shutdown_receiver.borrow(),
        }
    }
}

fn snapshot_ane_candidates(
    reloadable_config: &Arc<RwLock<ResolvedRuntimeConfig>>,
) -> Option<(
    PathBuf,
    Vec<DiscoveredAneCandidate>,
    Vec<ipc_protocol::ZeroGpuWarmTarget>,
)> {
    let config_guard = reloadable_config.read().ok()?;
    let worker_executable_path = config_guard.worker_executable_path.clone();
    let mut ane_models: Vec<_> = config_guard
        .discovered_models
        .iter()
        .filter(|model| model.model_family == config::BONSAI_ANE_MODEL_FAMILY)
        .collect();
    // Warm smaller bundles (2B) ahead of larger ones (4B, 9B) so the fastest
    // bundle parks first while larger tiers finish warming behind it.
    ane_models.sort_by(|left, right| left.model_id.cmp(&right.model_id));
    let mut candidates = Vec::with_capacity(ane_models.len());
    let mut warm_targets = Vec::new();
    for model in ane_models {
        candidates.push(DiscoveredAneCandidate {
            model_id: model.model_id.clone(),
            model_directory: model.model_directory.clone(),
        });
        if let Some(policy) = config_guard.model_policy_catalog.get(&model.model_id) {
            warm_targets.push(ipc_protocol::ZeroGpuWarmTarget {
                model_directory: policy.model_directory.to_string_lossy().into_owned(),
                model_configuration: policy.worker_model_configuration.clone(),
            });
        }
    }
    Some((worker_executable_path, candidates, warm_targets))
}

fn prune_removed_stamps(
    stamp_store: &NeuralEnginePrewarmStampStore,
    candidates: &[DiscoveredAneCandidate],
) {
    let live_keys: BTreeSet<String> = candidates
        .iter()
        .map(|candidate| canonical_path_key(&candidate.model_directory))
        .collect();
    if let Err(prune_error) = stamp_store.prune_missing_models(&live_keys) {
        tracing::warn!(
            error = %prune_error,
            "could not prune stale Neural Engine prewarm stamps"
        );
    }
}

/// Defers or pauses background prewarm whenever the live serving worker is
/// loading a model, running a request, or currently holding a resident
/// pure-ANE (`bonsai_ane`) model (so external prewarm never contends with
/// in-process background warmup or evicts the resident ANE model from `aned`).
pub(super) fn should_defer_for_active_worker(
    health_snapshot: &WorkerHealthSnapshot,
    ane_candidate_ids: &BTreeSet<String>,
) -> bool {
    health_snapshot.model_load_in_flight.is_some()
        || health_snapshot.activity != WorkerActivity::Idle
        || health_snapshot
            .ready_model_id
            .as_deref()
            .is_some_and(|ready_id| ane_candidate_ids.contains(ready_id))
}

async fn run_worker_prewarm_subprocess(
    worker_executable_path: PathBuf,
    model_directory: PathBuf,
    worker_handle: WorkerHandle,
    mut shutdown_receiver: watch::Receiver<bool>,
    subprocess_timeout: Duration,
) -> Result<(), NeuralEnginePrewarmError> {
    let empty_ane_ids = BTreeSet::new();
    if *shutdown_receiver.borrow() {
        return Err(NeuralEnginePrewarmError::ShutdownRequested);
    }
    if should_defer_for_active_worker(&worker_handle.worker_health_snapshot(), &empty_ane_ids) {
        return Err(NeuralEnginePrewarmError::YieldedToLiveRequest);
    }
    let mut child = Command::new(&worker_executable_path)
        .arg(PREWARM_NEURAL_ENGINE_FLAG)
        .arg(&model_directory)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(NeuralEnginePrewarmError::LaunchFailed)?;
    // Drain stderr concurrently so verbose framework logs can never fill the
    // OS pipe buffer and deadlock `child.wait()`.
    let stderr_drain_task = child
        .stderr
        .take()
        .map(|stderr_pipe| tokio::spawn(drain_bounded_stderr(stderr_pipe)));
    let deadline = tokio::time::sleep(subprocess_timeout);
    tokio::pin!(deadline);

    let exit_status = tokio::select! {
        wait_outcome = child.wait() => {
            wait_outcome.map_err(NeuralEnginePrewarmError::LaunchFailed)?
        }
        () = wait_for_active_worker(&worker_handle) => {
            terminate_prewarm_child(&mut child).await;
            return Err(NeuralEnginePrewarmError::YieldedToLiveRequest);
        }
        () = &mut deadline => {
            terminate_prewarm_child(&mut child).await;
            return Err(NeuralEnginePrewarmError::TimedOut {
                timeout_seconds: subprocess_timeout.as_secs(),
            });
        }
        () = wait_for_shutdown(&mut shutdown_receiver) => {
            terminate_prewarm_child(&mut child).await;
            return Err(NeuralEnginePrewarmError::ShutdownRequested);
        }
    };
    if exit_status.success() {
        return Ok(());
    }
    if exit_status.code() == Some(SKIPPED_OVER_BUDGET_EXIT_STATUS_CODE) {
        return Err(NeuralEnginePrewarmError::SkippedOverDiskCacheBudget);
    }
    let stderr_tail = match stderr_drain_task {
        Some(task) => task.await.unwrap_or_default(),
        None => String::new(),
    };
    Err(NeuralEnginePrewarmError::SubprocessFailed {
        exit_status: exit_status.to_string(),
        stderr_tail,
    })
}

async fn wait_for_active_worker(worker_handle: &WorkerHandle) {
    let empty_ane_ids = BTreeSet::new();
    loop {
        if should_defer_for_active_worker(&worker_handle.worker_health_snapshot(), &empty_ane_ids) {
            return;
        }
        tokio::time::sleep(PREWARM_YIELD_POLL_INTERVAL).await;
    }
}

/// Resolves once `shutdown_receiver` observes `true` or the sender closes,
/// ignoring spurious `false` updates and honoring an already-set `true` flag.
pub(super) async fn wait_for_shutdown(shutdown_receiver: &mut watch::Receiver<bool>) {
    while !*shutdown_receiver.borrow() {
        if shutdown_receiver.changed().await.is_err() {
            return;
        }
    }
}

async fn terminate_prewarm_child(child: &mut tokio::process::Child) {
    let _ = child.kill().await;
    let _ = child.wait().await;
}

/// Drains a child's stderr pipe to EOF while retaining at most
/// `MAX_CAPTURED_STDERR_BYTES` bytes for failure diagnostics.
async fn drain_bounded_stderr(mut stderr_pipe: tokio::process::ChildStderr) -> String {
    let mut captured_bytes = Vec::new();
    let mut read_chunk = [0_u8; 1_024];
    loop {
        match stderr_pipe.read(&mut read_chunk).await {
            Ok(0) | Err(_) => break,
            Ok(bytes_read) => {
                let remaining_capacity =
                    MAX_CAPTURED_STDERR_BYTES.saturating_sub(captured_bytes.len());
                if remaining_capacity > 0 {
                    captured_bytes
                        .extend_from_slice(&read_chunk[..bytes_read.min(remaining_capacity)]);
                }
            }
        }
    }
    String::from_utf8_lossy(&captured_bytes).trim().to_owned()
}

#[cfg(test)]
#[path = "coordinator_tests.rs"]
mod tests;
