//! The worker-facing executor facade: `WorkerHandle` admission, the chat and
//! worker-request executor implementations, and the health snapshot they publish.

pub(crate) mod chat;
pub(crate) mod worker_request;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use crate::{
    AstroSsdPromptCacheClearOutcome, CompletionAttributionLog, GenerationPerformanceLog,
    ImageGenerationTimeouts, RuntimeModelPolicy, WorkerControlError, WorkerHealthSnapshot,
    WorkerHealthStatus, WorkerProcess, WorkerTerminationOutcome,
};
use ipc_protocol::{WorkerRuntimeFeatureConfiguration, WorkerStartupConfiguration};
use tokio::sync::{Semaphore, mpsc, oneshot};

use crate::worker;
use crate::worker::loop_types::WorkerLoopCommand;
use crate::worker::memory::limit::MlxMemoryLimitUpdateOutcome;

const WORKER_COMMAND_CAPACITY: usize = 8;
const DEFAULT_WORKER_CANCELLATION_ACKNOWLEDGEMENT_TIMEOUT: Duration = Duration::from_secs(60);

/// How many requests can wait in the queue when one request is already active.
/// A second request waits in the queue; the (QUEUE_DEPTH + 1)th request is
/// rejected immediately with CapacityUnavailable.
pub(crate) const GENERATION_QUEUE_DEPTH: usize = 8;
/// Permit pool size shared across all active request modalities (`lcm(1..=8) = 840`).
///
/// Dividing `840` equally by `admitted_slots` (`1..=8`) gives every concurrent
/// chat slot an exact integer permit share while exclusive modalities (image,
/// speech, embeddings, decisions, transcription, prompt counting, and model
/// swaps) acquire all `840` permits so they remain strictly serialized in FIFO
/// order.
pub(crate) const ACTIVE_GENERATION_SLOTS: usize = 840;

/// Exposes the generation queue depth constant for tests and configuration.
pub struct GenerationQueueDepth;

impl GenerationQueueDepth {
    /// Returns the maximum number of requests that can wait in the queue
    /// when one request is already active.
    #[must_use]
    pub const fn value() -> usize {
        GENERATION_QUEUE_DEPTH
    }
}

/// Cloneable HTTP-side handle for the one local worker process.
///
/// Requests are processed serially (one at a time). When a request is active,
/// up to `GENERATION_QUEUE_DEPTH` additional requests wait in a FIFO queue.
/// Requests beyond the queue depth are rejected immediately with
/// `CapacityUnavailable`.
#[derive(Clone)]
pub struct WorkerHandle {
    /// Permit for the active generation slot. Only one generation runs at a time.
    /// Acquired (awaited) by the next queued request when the current generation
    /// completes and releases its permit.
    pub(super) active_generation_permits: Arc<Semaphore>,
    /// Permits for the FIFO queue. Each queued request reserves one permit;
    /// when the active slot becomes available, the permit is promoted to an
    /// active-generation permit and the queue permit is released.
    pub(super) generation_queue_permits: Arc<Semaphore>,
    /// Single-slot gate for large-context chat `Generate` requests (#3620).
    ///
    /// Strict lock order across the daemon's semaphores:
    /// `generation_queue_permits` -> `large_context_slot_permits` ->
    /// `active_generation_permits`. Only chat `Generate` requests above
    /// `LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS` acquire this permit, so
    /// overlapping long-context threads serialize cleanly while short requests
    /// still interleave in parallel slots and exclusive modalities never
    /// deadlock.
    pub(super) large_context_slot_permits: Arc<Semaphore>,
    pub(super) command_sender: Option<mpsc::Sender<WorkerLoopCommand>>,
    pub(super) health_snapshot: Arc<RwLock<WorkerHealthSnapshot>>,
    /// Live `runtime.idle_model_unload_seconds`, shared with the worker loop.
    /// Zero until the daemon applies its configuration, so a handle launched
    /// outside the daemon never unloads a model on its own.
    pub(super) idle_model_unload_seconds: Arc<AtomicU64>,
    /// When the worker loop's idle clock last restarted, as wall-clock
    /// milliseconds; zero until a worker loop runs.
    pub(crate) idle_clock_last_activity_millis: Arc<AtomicU64>,
    /// Shared cancellation trigger checked while a GPU-backed N-gram job owns the loop.
    pub(super) active_ngram_cancel: Arc<crate::worker::ngram_database::NgramCancelSignal>,
}

/// Everything a launch needs beyond the worker executable path: the two
/// supervision timeouts, the image lifecycle bounds, the two telemetry logs,
/// the trusted policy catalog, and the optional explicit startup
/// configuration. The public `launch*` constructors keep their own call
/// signatures and assemble this bundle for the shared launch path.
struct WorkerLaunchDependencies {
    worker_model_load_timeout: Duration,
    worker_cancellation_acknowledgement_timeout: Duration,
    image_generation_timeouts: ImageGenerationTimeouts,
    performance_log: GenerationPerformanceLog,
    completion_log: CompletionAttributionLog,
    model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    worker_startup_configuration: Option<WorkerStartupConfiguration>,
}

impl WorkerLaunchDependencies {
    fn new(
        worker_model_load_timeout: Duration,
        performance_log: GenerationPerformanceLog,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    ) -> Self {
        Self {
            worker_model_load_timeout,
            worker_cancellation_acknowledgement_timeout:
                DEFAULT_WORKER_CANCELLATION_ACKNOWLEDGEMENT_TIMEOUT,
            image_generation_timeouts: ImageGenerationTimeouts::DEFAULT,
            performance_log,
            completion_log: CompletionAttributionLog::disabled(),
            model_policy_catalog,
            worker_startup_configuration: None,
        }
    }
}

impl WorkerHandle {
    /// Creates a handle that reports an unavailable worker without starting a process.
    #[must_use]
    pub fn unavailable() -> Self {
        Self {
            active_generation_permits: Arc::new(Semaphore::new(ACTIVE_GENERATION_SLOTS)),
            generation_queue_permits: Arc::new(Semaphore::new(GENERATION_QUEUE_DEPTH)),
            large_context_slot_permits: Arc::new(Semaphore::new(1)),
            command_sender: None,
            idle_model_unload_seconds: Arc::new(AtomicU64::new(0)),
            idle_clock_last_activity_millis: Arc::new(AtomicU64::new(0)),
            active_ngram_cancel: Arc::new(
                crate::worker::ngram_database::NgramCancelSignal::default(),
            ),
            health_snapshot: Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
                WorkerHealthStatus::Unavailable,
            ))),
        }
    }

    /// Launches one idle worker with explicit load timeout and model lookup for hot-swap.
    pub async fn launch(
        worker_executable_path: impl AsRef<Path>,
        worker_model_load_timeout: Duration,
        performance_log: GenerationPerformanceLog,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    ) -> Result<Self, WorkerControlError> {
        let launch_dependencies = WorkerLaunchDependencies::new(
            worker_model_load_timeout,
            performance_log,
            model_policy_catalog,
        );
        Self::launch_with_optional_startup_configuration(
            worker_executable_path,
            launch_dependencies,
        )
        .await
    }

    /// Launches a production worker with daemon-resolved bootstrap settings.
    pub async fn launch_with_startup_configuration(
        worker_executable_path: impl AsRef<Path>,
        worker_model_load_timeout: Duration,
        performance_log: GenerationPerformanceLog,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
        worker_startup_configuration: WorkerStartupConfiguration,
    ) -> Result<Self, WorkerControlError> {
        let mut launch_dependencies = WorkerLaunchDependencies::new(
            worker_model_load_timeout,
            performance_log,
            model_policy_catalog,
        );
        launch_dependencies.worker_startup_configuration = Some(worker_startup_configuration);
        Self::launch_with_optional_startup_configuration(
            worker_executable_path,
            launch_dependencies,
        )
        .await
    }

    /// Launches a production worker with explicit daemon-owned image lifecycle bounds.
    pub async fn launch_with_startup_configuration_and_image_generation_timeouts(
        worker_executable_path: impl AsRef<Path>,
        worker_model_load_timeout: Duration,
        image_generation_timeouts: ImageGenerationTimeouts,
        performance_log: GenerationPerformanceLog,
        completion_log: CompletionAttributionLog,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
        worker_startup_configuration: WorkerStartupConfiguration,
    ) -> Result<Self, WorkerControlError> {
        let mut launch_dependencies = WorkerLaunchDependencies::new(
            worker_model_load_timeout,
            performance_log,
            model_policy_catalog,
        );
        launch_dependencies.image_generation_timeouts = image_generation_timeouts;
        launch_dependencies.completion_log = completion_log;
        launch_dependencies.worker_startup_configuration = Some(worker_startup_configuration);
        Self::launch_with_optional_startup_configuration(
            worker_executable_path,
            launch_dependencies,
        )
        .await
    }

    /// Launches one idle worker with an explicit cancellation acknowledgement timeout.
    pub async fn launch_with_cancellation_acknowledgement_timeout(
        worker_executable_path: impl AsRef<Path>,
        worker_model_load_timeout: Duration,
        worker_cancellation_acknowledgement_timeout: Duration,
        performance_log: GenerationPerformanceLog,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    ) -> Result<Self, WorkerControlError> {
        let mut launch_dependencies = WorkerLaunchDependencies::new(
            worker_model_load_timeout,
            performance_log,
            model_policy_catalog,
        );
        launch_dependencies.worker_cancellation_acknowledgement_timeout =
            worker_cancellation_acknowledgement_timeout;
        Self::launch_with_optional_startup_configuration(
            worker_executable_path,
            launch_dependencies,
        )
        .await
    }

    /// Launches a worker with explicit image lifecycle bounds for controlled deployments and tests.
    pub async fn launch_with_image_generation_timeouts(
        worker_executable_path: impl AsRef<Path>,
        worker_model_load_timeout: Duration,
        worker_cancellation_acknowledgement_timeout: Duration,
        image_generation_timeouts: ImageGenerationTimeouts,
        performance_log: GenerationPerformanceLog,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    ) -> Result<Self, WorkerControlError> {
        let mut launch_dependencies = WorkerLaunchDependencies::new(
            worker_model_load_timeout,
            performance_log,
            model_policy_catalog,
        );
        launch_dependencies.worker_cancellation_acknowledgement_timeout =
            worker_cancellation_acknowledgement_timeout;
        launch_dependencies.image_generation_timeouts = image_generation_timeouts;
        Self::launch_with_optional_startup_configuration(
            worker_executable_path,
            launch_dependencies,
        )
        .await
    }

    async fn launch_with_optional_startup_configuration(
        worker_executable_path: impl AsRef<Path>,
        launch_dependencies: WorkerLaunchDependencies,
    ) -> Result<Self, WorkerControlError> {
        let WorkerLaunchDependencies {
            worker_model_load_timeout,
            worker_cancellation_acknowledgement_timeout,
            image_generation_timeouts,
            performance_log,
            completion_log,
            model_policy_catalog,
            worker_startup_configuration,
        } = launch_dependencies;
        let worker_process = match worker_startup_configuration {
            Some(worker_startup_configuration) => {
                WorkerProcess::launch_with_startup_configuration(
                    worker_executable_path.as_ref(),
                    worker_startup_configuration,
                )
                .await?
            }
            None => WorkerProcess::launch(worker_executable_path.as_ref()).await?,
        };
        let (command_sender, command_receiver) = mpsc::channel(WORKER_COMMAND_CAPACITY);
        let health_snapshot = Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
            WorkerHealthStatus::Loading,
        )));
        let active_generation_permits = Arc::new(Semaphore::new(ACTIVE_GENERATION_SLOTS));
        let generation_queue_permits = Arc::new(Semaphore::new(GENERATION_QUEUE_DEPTH));
        let large_context_slot_permits = Arc::new(Semaphore::new(1));
        let idle_model_unload_seconds = Arc::new(AtomicU64::new(0));
        let idle_clock_last_activity_millis = Arc::new(AtomicU64::new(0));
        let active_ngram_cancel =
            Arc::new(crate::worker::ngram_database::NgramCancelSignal::default());

        tokio::spawn(worker::run_worker(
            worker_process,
            command_receiver,
            Arc::clone(&health_snapshot),
            worker_model_load_timeout,
            worker_cancellation_acknowledgement_timeout,
            image_generation_timeouts,
            performance_log,
            completion_log,
            model_policy_catalog,
            Arc::clone(&active_generation_permits),
            Arc::clone(&generation_queue_permits),
            Arc::clone(&idle_model_unload_seconds),
            Arc::clone(&idle_clock_last_activity_millis),
            Arc::clone(&active_ngram_cancel),
        ));

        Ok(Self {
            active_generation_permits,
            generation_queue_permits,
            large_context_slot_permits,
            command_sender: Some(command_sender),
            health_snapshot,
            idle_model_unload_seconds,
            idle_clock_last_activity_millis,
            active_ngram_cancel,
        })
    }

    /// The idle-unload span and how long the loaded model has left, for
    /// `/v1/status`.
    #[must_use]
    pub(crate) fn idle_model_unload_countdown(
        &self,
    ) -> crate::worker::idle_model_unload::IdleModelUnloadCountdown {
        crate::worker::idle_model_unload::IdleModelUnloadCountdown::read(
            &self.idle_model_unload_seconds,
            &self.idle_clock_last_activity_millis,
        )
    }

    /// Sets how long a loaded model may stay unused before the worker loop
    /// unloads it; zero keeps it loaded. Takes effect on the next idle check.
    pub fn set_idle_model_unload_seconds(&self, idle_model_unload_seconds: u64) {
        self.idle_model_unload_seconds
            .store(idle_model_unload_seconds, Ordering::Relaxed);
    }

    /// Shuts down and reaps the owned inference worker process.
    pub async fn shutdown(self) -> Result<WorkerTerminationOutcome, WorkerControlError> {
        let Some(command_sender) = self.command_sender else {
            return Ok(WorkerTerminationOutcome::Graceful {
                process_exit_successful: true,
            });
        };
        let (shutdown_sender, shutdown_receiver) = oneshot::channel();
        command_sender
            .send(WorkerLoopCommand::Shutdown { shutdown_sender })
            .await
            .map_err(|_| WorkerControlError::MissingActiveWorker)?;

        shutdown_receiver
            .await
            .map_err(|_| WorkerControlError::MissingActiveWorker)?
    }

    /// Returns whether no generation is active or waiting in the FIFO queue.
    #[must_use]
    pub fn is_generation_idle_for_control_action(&self) -> bool {
        self.active_generation_permits.available_permits() == ACTIVE_GENERATION_SLOTS
            && self.generation_queue_permits.available_permits() == GENERATION_QUEUE_DEPTH
    }

    /// Computes how many active-generation permits one chat request requires.
    ///
    /// Concurrent `Generate` requests targeting the already-loaded model take
    /// `ACTIVE_GENERATION_SLOTS / admitted_slots`; requests that require a
    /// model load/swap or run `CountPromptTokens` take all `ACTIVE_GENERATION_SLOTS`
    /// permits so they execute exclusively.
    #[must_use]
    pub(in crate::worker) fn chat_slot_permit_count(
        &self,
        requested_model: &str,
        chat_work: crate::worker::loop_types::ChatWork,
    ) -> u32 {
        if chat_work != crate::worker::loop_types::ChatWork::Generate {
            return ACTIVE_GENERATION_SLOTS as u32;
        }
        let admitted_slots = self
            .health_snapshot
            .read()
            .ok()
            .filter(|snapshot| snapshot.ready_model_id.as_deref() == Some(requested_model))
            .and_then(|snapshot| snapshot.parallel_slots.as_ref().map(|s| s.admitted_slots))
            .unwrap_or(1)
            .clamp(1, 8);
        (ACTIVE_GENERATION_SLOTS / usize::from(admitted_slots)) as u32
    }

    /// Replaces the owned worker process while keeping the REST application alive.
    pub async fn restart_worker(
        &self,
        worker_executable_path: PathBuf,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
        expected_configuration_generation: String,
    ) -> Result<WorkerRuntimeFeatureConfiguration, WorkerControlError> {
        self.restart_worker_with_optional_startup_configuration(
            worker_executable_path,
            model_policy_catalog,
            None,
            expected_configuration_generation,
        )
        .await
    }

    /// Replaces the production worker using daemon-resolved bootstrap settings.
    pub async fn restart_worker_with_startup_configuration(
        &self,
        worker_executable_path: PathBuf,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
        worker_startup_configuration: WorkerStartupConfiguration,
    ) -> Result<WorkerRuntimeFeatureConfiguration, WorkerControlError> {
        let expected_configuration_generation = worker_startup_configuration
            .configuration_generation
            .clone();
        self.restart_worker_with_optional_startup_configuration(
            worker_executable_path,
            model_policy_catalog,
            Some(worker_startup_configuration),
            expected_configuration_generation,
        )
        .await
    }

    /// Sends one control command to the worker loop and awaits its reply channel,
    /// mapping a closed command or reply channel to `MissingActiveWorker`.
    async fn send_control_command<Outcome>(
        &self,
        build_command: impl FnOnce(
            oneshot::Sender<Result<Outcome, WorkerControlError>>,
        ) -> WorkerLoopCommand,
    ) -> Result<Outcome, WorkerControlError> {
        let command_sender = self
            .command_sender
            .as_ref()
            .ok_or(WorkerControlError::MissingActiveWorker)?;
        let (reply_sender, reply_receiver) = oneshot::channel();
        command_sender
            .send(build_command(reply_sender))
            .await
            .map_err(|_| WorkerControlError::MissingActiveWorker)?;
        reply_receiver
            .await
            .map_err(|_| WorkerControlError::MissingActiveWorker)?
    }

    async fn restart_worker_with_optional_startup_configuration(
        &self,
        worker_executable_path: PathBuf,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
        worker_startup_configuration: Option<WorkerStartupConfiguration>,
        expected_configuration_generation: String,
    ) -> Result<WorkerRuntimeFeatureConfiguration, WorkerControlError> {
        if !self.is_generation_idle_for_control_action() {
            return Err(WorkerControlError::GenerationBusy);
        }
        self.send_control_command(|restart_sender| WorkerLoopCommand::RestartWorker {
            worker_executable_path,
            model_policy_catalog,
            worker_startup_configuration,
            expected_configuration_generation,
            restart_sender,
        })
        .await
    }

    /// Applies an idle MLX ceiling immediately or queues it behind one active request.
    pub async fn update_mlx_memory_limit(
        &self,
        effective_mlx_memory_ceiling_bytes: u64,
        configuration_generation: String,
    ) -> Result<MlxMemoryLimitUpdateOutcome, WorkerControlError> {
        self.send_control_command(|update_sender| WorkerLoopCommand::UpdateMlxMemoryLimit {
            effective_mlx_memory_ceiling_bytes,
            configuration_generation,
            update_sender,
        })
        .await
    }

    /// Replaces discovery-derived model policies without restarting the idle worker process.
    pub async fn update_model_policy_catalog(
        &self,
        model_policy_catalog: Arc<HashMap<String, RuntimeModelPolicy>>,
    ) -> Result<(), WorkerControlError> {
        self.send_control_command(
            |update_sender| WorkerLoopCommand::UpdateModelPolicyCatalog {
                model_policy_catalog,
                update_sender,
            },
        )
        .await
    }

    /// Stages generation attribution before a memory command can race to acknowledgement.
    pub fn stage_memory_configuration_generation(&self, configuration_generation: String) {
        if let Ok(mut worker_health_snapshot) = self.health_snapshot.write() {
            worker_health_snapshot.pending_configuration_generation =
                Some(configuration_generation);
        }
    }

    /// Finalizes generation attribution after the memory control outcome is known.
    pub fn record_memory_configuration_generation(
        &self,
        configuration_generation: String,
        update_outcome: MlxMemoryLimitUpdateOutcome,
    ) {
        if let Ok(mut worker_health_snapshot) = self.health_snapshot.write() {
            if update_outcome == MlxMemoryLimitUpdateOutcome::Applied {
                if let Some(worker_configuration) = worker_health_snapshot
                    .worker_runtime_feature_configuration
                    .as_mut()
                {
                    worker_configuration.configuration_generation = configuration_generation;
                }
                worker_health_snapshot.pending_configuration_generation = None;
            } else if update_outcome == MlxMemoryLimitUpdateOutcome::Rejected {
                worker_health_snapshot.pending_configuration_generation = None;
            }
        }
    }

    async fn send_worker_command<Reply>(
        &self,
        build_command: impl FnOnce(oneshot::Sender<Reply>) -> WorkerLoopCommand,
    ) -> Result<Reply, WorkerControlError> {
        let command_sender = self
            .command_sender
            .as_ref()
            .ok_or(WorkerControlError::MissingActiveWorker)?;
        let (reply_sender, reply_receiver) = oneshot::channel();
        command_sender
            .send(build_command(reply_sender))
            .await
            .map_err(|_| WorkerControlError::MissingActiveWorker)?;
        reply_receiver
            .await
            .map_err(|_| WorkerControlError::MissingActiveWorker)
    }

    /// Applies a full astro SSD prompt cache clear immediately or queues the newest scope until idle.
    pub async fn clear_astro_ssd_prompt_cache(
        &self,
        model_id: Option<String>,
    ) -> Result<AstroSsdPromptCacheClearOutcome, WorkerControlError> {
        self.clear_astro_ssd_prompt_cache_with_scope(
            model_id,
            ipc_protocol::AstroSsdPromptCacheClearScope::All,
        )
        .await
    }

    /// Applies an astro SSD prompt cache clear with the specified artifact scope immediately
    /// or queues it until active generation drains.
    pub async fn clear_astro_ssd_prompt_cache_with_scope(
        &self,
        model_id: Option<String>,
        clear_scope: ipc_protocol::AstroSsdPromptCacheClearScope,
    ) -> Result<AstroSsdPromptCacheClearOutcome, WorkerControlError> {
        self.send_worker_command(|clear_sender| WorkerLoopCommand::ClearAstroSsdPromptCache {
            model_id,
            clear_scope,
            clear_sender,
        })
        .await?
    }

    /// Unloads the loaded model when no request is running or waiting.
    pub async fn unload_model(
        &self,
    ) -> Result<crate::worker::model_unload_request::ModelUnloadOutcome, WorkerControlError> {
        self.send_worker_command(|unload_sender| WorkerLoopCommand::UnloadModel { unload_sender })
            .await
    }

    /// Cleanly cancels the currently active generation or GPU N-gram request, returning
    /// `true` when an active request was cancelled and `false` when idle.
    pub async fn cancel_active_request(&self) -> Result<bool, WorkerControlError> {
        if self.active_ngram_cancel.trigger_if_active() {
            return Ok(true);
        }
        self.send_worker_command(|reply_sender| WorkerLoopCommand::CancelActiveRequest {
            reply_sender,
        })
        .await
    }

    /// Acquires an exclusive generation lease and dispatches a Qwen4 N-gram job,
    /// returning a bounded channel of streaming progress and terminal completion items.
    pub async fn run_ngram_worker_job(
        &self,
        request_id: ipc_protocol::RequestId,
        job: ngram_database_contract::NgramWorkerJob,
    ) -> Result<
        mpsc::Receiver<crate::worker::ngram_database::NgramJobStreamItem>,
        crate::GenerationStartError,
    > {
        let Some(command_sender) = self.command_sender.as_ref() else {
            return Err(crate::GenerationStartError::WorkerUnavailable);
        };
        let queue_permit = Arc::clone(&self.generation_queue_permits)
            .try_acquire_owned()
            .map_err(|_| crate::GenerationStartError::CapacityUnavailable)?;
        let active_generation_permit = Arc::clone(&self.active_generation_permits)
            .acquire_many_owned(ACTIVE_GENERATION_SLOTS as u32)
            .await
            .map_err(|_| crate::GenerationStartError::WorkerUnavailable)?;
        drop(queue_permit);
        let (stream_sender, stream_receiver) = mpsc::channel(32);
        command_sender
            .send(WorkerLoopCommand::NgramDatabase {
                active_generation_permit,
                request_id,
                job,
                stream_sender,
            })
            .await
            .map_err(|_| crate::GenerationStartError::WorkerUnavailable)?;
        Ok(stream_receiver)
    }
}
