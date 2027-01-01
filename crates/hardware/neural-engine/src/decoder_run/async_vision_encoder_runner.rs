//! Dedicated background Apple Neural Engine worker thread for overlapping
//! multi-image vision encoding with GPU prompt prefill (issues #3689, #3792,
//! #3793, #3794).
//!
//! Moving `VisionEncoderRunner` onto one persistent background thread lets the
//! MLX owner thread run GPU prompt prefill for Span `k` while Apple `aned`
//! encodes upcoming images concurrently, with zero `unsafe` code, lock-free
//! atomic residency/activity snapshots (avoiding synchronous channel stalls
//! behind an in-flight `predict()`), worker-thread `aned` exclusion release the
//! instant `predict()` returns (#3793), cooperative queue cancellation (#3792),
//! and guaranteed drain-on-drop cleanup.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use super::run_error::DecoderRunError;
use super::vision_encoder_runner::VisionEncoderRunner;

type VisionRunnerTask = Box<dyn FnOnce(&mut VisionEncoderRunner) + Send>;

/// Hook invoked on the `"ane-vision-encoder"` worker thread immediately after
/// a background vision task exits `predict()` (or aborts on cancellation /
/// error), before the completion channel unblocks (#3793, #3794).
pub type AsyncVisionWorkerExitHook = Box<dyn FnOnce(Option<&AsyncVisionEncodeOutcome>) + Send>;

/// Hook invoked on the `"ane-vision-encoder"` worker thread immediately after
/// a non-blocking bucket prewarm finishes loading (or fails) (#3799).
pub type AsyncVisionBucketLoadExitHook = Box<dyn FnOnce(Result<bool, &DecoderRunError>) + Send>;

enum VisionWorkerCommand {
    Run(VisionRunnerTask),
    Shutdown,
}

/// Completed output and wall-clock telemetry from one background ANE vision
/// encode.
#[derive(Debug)]
pub struct AsyncVisionEncodeOutcome {
    pub row_major_fp16: Vec<u16>,
    pub bucket_patches: usize,
    pub was_cold_bucket_load: bool,
    pub bucket_load_ms: u64,
    pub predict_ms: u64,
}

/// Lock-free atomic mirror of the worker thread's bucket residency and active
/// execution stage so status queries never block behind an in-flight 2 s
/// `predict()` call (#3794).
#[derive(Default)]
struct AsyncVisionLiveState {
    loaded_bucket_mask: AtomicU64,
    loaded_bucket_count: AtomicU32,
    active_bucket_patches: AtomicU32,
    active_is_loading_bucket: AtomicBool,
    queued_or_active_tasks: AtomicUsize,
}

struct QueuedWorkerTaskGuard {
    live_state: Arc<AsyncVisionLiveState>,
}

impl QueuedWorkerTaskGuard {
    fn enter(live_state: Arc<AsyncVisionLiveState>) -> Self {
        live_state
            .queued_or_active_tasks
            .fetch_add(1, Ordering::AcqRel);
        Self { live_state }
    }
}

impl Drop for QueuedWorkerTaskGuard {
    fn drop(&mut self) {
        self.live_state
            .queued_or_active_tasks
            .fetch_sub(1, Ordering::AcqRel);
    }
}

impl AsyncVisionLiveState {
    fn sync_from_runner(&self, runner: &VisionEncoderRunner) {
        self.loaded_bucket_mask
            .store(runner.loaded_bucket_bitmask(), Ordering::Release);
        let count = u32::try_from(runner.loaded_bucket_count()).unwrap_or(u32::MAX);
        self.loaded_bucket_count.store(count, Ordering::Release);
    }
}

struct ActiveWorkerBucketGuard<'a> {
    live_state: &'a AsyncVisionLiveState,
}

impl<'a> ActiveWorkerBucketGuard<'a> {
    fn enter(
        live_state: &'a AsyncVisionLiveState,
        bucket_patches: usize,
        is_loading: bool,
    ) -> Self {
        let bucket_u32 = u32::try_from(bucket_patches).unwrap_or(u32::MAX);
        live_state
            .active_is_loading_bucket
            .store(is_loading, Ordering::Release);
        live_state
            .active_bucket_patches
            .store(bucket_u32, Ordering::Release);
        Self { live_state }
    }

    fn mark_predicting(&self) {
        self.live_state
            .active_is_loading_bucket
            .store(false, Ordering::Release);
    }
}

impl Drop for ActiveWorkerBucketGuard<'_> {
    fn drop(&mut self) {
        self.live_state
            .active_bucket_patches
            .store(0, Ordering::Release);
        self.live_state
            .active_is_loading_bucket
            .store(false, Ordering::Release);
    }
}

struct WorkerExitHookGuard {
    hook: Option<AsyncVisionWorkerExitHook>,
}

impl WorkerExitHookGuard {
    fn new(hook: Option<AsyncVisionWorkerExitHook>) -> Self {
        Self { hook }
    }

    fn run(&mut self, outcome: Option<&AsyncVisionEncodeOutcome>) {
        if let Some(hook) = self.hook.take() {
            hook(outcome);
        }
    }
}

impl Drop for WorkerExitHookGuard {
    fn drop(&mut self) {
        if let Some(hook) = self.hook.take() {
            hook(None);
        }
    }
}

struct BucketLoadExitHookGuard {
    hook: Option<AsyncVisionBucketLoadExitHook>,
}

impl BucketLoadExitHookGuard {
    fn new(hook: Option<AsyncVisionBucketLoadExitHook>) -> Self {
        Self { hook }
    }

    fn run(&mut self, outcome: Result<bool, &DecoderRunError>) {
        if let Some(hook) = self.hook.take() {
            hook(outcome);
        }
    }
}

impl Drop for BucketLoadExitHookGuard {
    fn drop(&mut self) {
        if let Some(hook) = self.hook.take() {
            let aborted = DecoderRunError::Vision("background ANE bucket load aborted".to_owned());
            hook(Err(&aborted));
        }
    }
}

/// Completion handle for one in-flight background ANE vision encode.
///
/// Dropping this handle before calling [`Self::wait`] blocks until the
/// background worker finishes (or cancels) the task so `aned` never executes
/// after a request or tower tears down.
pub struct PendingAsyncVisionEncode {
    completion: Option<Receiver<Result<AsyncVisionEncodeOutcome, DecoderRunError>>>,
    is_ready: Arc<AtomicBool>,
}

impl std::fmt::Debug for PendingAsyncVisionEncode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PendingAsyncVisionEncode")
            .field("pending", &self.completion.is_some())
            .field("is_ready", &self.is_ready())
            .finish()
    }
}

impl PendingAsyncVisionEncode {
    /// Non-blocking check returning `true` once the background worker thread
    /// has finished encoding this image and published its result (#3792).
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.is_ready.load(Ordering::Acquire)
    }

    /// Blocks until the background ANE vision encode finishes and returns the
    /// row-major fp16 visual embeddings with load/predict timings.
    pub fn wait(mut self) -> Result<AsyncVisionEncodeOutcome, DecoderRunError> {
        let Some(completion_receiver) = self.completion.take() else {
            return Err(DecoderRunError::Vision(
                "pending ANE vision encode was already awaited".to_owned(),
            ));
        };
        completion_receiver.recv().map_err(|_| {
            DecoderRunError::Vision("background ANE vision worker disconnected".to_owned())
        })?
    }
}

impl Drop for PendingAsyncVisionEncode {
    fn drop(&mut self) {
        if let Some(completion_receiver) = self.completion.take() {
            // Drain the worker response before returning so any worker-held
            // ANE exclusion latch has exited `predict()` and dropped cleanly.
            let _ = completion_receiver.recv();
        }
    }
}

/// Persistent single-thread ANE vision executor owning one
/// [`VisionEncoderRunner`].
pub struct AsyncVisionEncoderRunner {
    command_tx: Sender<VisionWorkerCommand>,
    patch_buckets: Arc<[usize]>,
    live_state: Arc<AsyncVisionLiveState>,
    worker_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for AsyncVisionEncoderRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AsyncVisionEncoderRunner")
            .field("active", &self.worker_thread.is_some())
            .field("loaded_bucket_count", &self.loaded_bucket_count())
            .finish()
    }
}

impl AsyncVisionEncoderRunner {
    /// Spawns the dedicated `"ane-vision-encoder"` worker thread owning
    /// `runner`.
    pub fn spawn(runner: VisionEncoderRunner) -> Result<Self, DecoderRunError> {
        let patch_buckets: Arc<[usize]> = runner.patch_buckets().into();
        let live_state = Arc::new(AsyncVisionLiveState::default());
        live_state.sync_from_runner(&runner);
        let worker_live_state = Arc::clone(&live_state);
        let (command_tx, command_rx) = mpsc::channel::<VisionWorkerCommand>();
        let worker_thread = thread::Builder::new()
            .name("ane-vision-encoder".to_owned())
            .spawn(move || run_vision_worker_loop(runner, worker_live_state, command_rx))
            .map_err(|error| {
                DecoderRunError::Vision(format!(
                    "failed to spawn background ANE vision worker thread: {error}"
                ))
            })?;
        Ok(Self {
            command_tx,
            patch_buckets,
            live_state,
            worker_thread: Some(worker_thread),
        })
    }

    /// Submits one preprocessed image to encode asynchronously on the
    /// background ANE worker thread, loading its bucket lazily if needed.
    pub fn submit_encode_image_patches(
        &self,
        patch_rows_f32: Vec<f32>,
        grid_height: usize,
        grid_width: usize,
    ) -> Result<PendingAsyncVisionEncode, DecoderRunError> {
        self.submit_encode_image_patches_with_hooks(
            patch_rows_f32,
            grid_height,
            grid_width,
            None,
            None,
        )
    }

    /// Submits one preprocessed image with optional cooperative cancellation
    /// (`cancel_token`) and a worker-thread exit hook (`on_worker_exit`) that
    /// runs immediately when `predict()` finishes (#3792, #3793, #3794).
    pub fn submit_encode_image_patches_with_hooks(
        &self,
        patch_rows_f32: Vec<f32>,
        grid_height: usize,
        grid_width: usize,
        cancel_token: Option<Arc<AtomicBool>>,
        on_worker_exit: Option<AsyncVisionWorkerExitHook>,
    ) -> Result<PendingAsyncVisionEncode, DecoderRunError> {
        let (reply_tx, reply_rx) = mpsc::channel();
        let is_ready = Arc::new(AtomicBool::new(false));
        let worker_ready = Arc::clone(&is_ready);
        let live_state = Arc::clone(&self.live_state);
        let queued_task_guard = QueuedWorkerTaskGuard::enter(Arc::clone(&self.live_state));
        let mut exit_hook_guard = WorkerExitHookGuard::new(on_worker_exit);

        self.send_task(Box::new(move |runner: &mut VisionEncoderRunner| {
            let _queued_task_guard = queued_task_guard;
            let outcome = if cancel_token
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                Err(DecoderRunError::Vision(
                    "background ANE vision encode cancelled".to_owned(),
                ))
            } else {
                encode_image_on_worker(
                    runner,
                    &live_state,
                    &patch_rows_f32,
                    grid_height,
                    grid_width,
                )
            };
            // Drop any `VisionInFlightPauseGuard` and publish live counters on
            // the worker thread immediately upon `predict()` exit (#3793).
            exit_hook_guard.run(outcome.as_ref().ok());
            worker_ready.store(true, Ordering::Release);
            let _ = reply_tx.send(outcome);
        }))?;

        Ok(PendingAsyncVisionEncode {
            completion: Some(reply_rx),
            is_ready,
        })
    }

    /// Lock-free count of patch-bucket Core ML programs currently held resident.
    #[must_use]
    pub fn loaded_bucket_count(&self) -> usize {
        self.live_state.loaded_bucket_count.load(Ordering::Acquire) as usize
    }

    /// Lock-free check returning `true` when `bucket_patches` is already
    /// resident on the worker thread.
    #[must_use]
    pub fn is_bucket_loaded(&self, bucket_patches: usize) -> bool {
        let Ok(slot_index) = self.patch_buckets.binary_search(&bucket_patches) else {
            return false;
        };
        if slot_index >= 64 {
            return false;
        }
        (self.live_state.loaded_bucket_mask.load(Ordering::Acquire) & (1_u64 << slot_index)) != 0
    }

    /// Lock-free check returning `true` while any encode or bucket-prewarm task
    /// is queued or running on the `"ane-vision-encoder"` worker thread (#3799).
    #[must_use]
    pub fn is_worker_busy(&self) -> bool {
        self.live_state
            .queued_or_active_tasks
            .load(Ordering::Acquire)
            > 0
    }

    /// Submits a non-blocking Core ML bucket load on `"ane-vision-encoder"` so
    /// idle prewarming never stalls the caller thread, invoking `on_worker_exit`
    /// on the worker thread immediately once loading finishes or fails (#3799).
    pub fn submit_load_bucket_with_hook(
        &self,
        bucket_patches: usize,
        on_worker_exit: Option<AsyncVisionBucketLoadExitHook>,
    ) -> Result<(), DecoderRunError> {
        let live_state = Arc::clone(&self.live_state);
        let queued_task_guard = QueuedWorkerTaskGuard::enter(Arc::clone(&self.live_state));
        let mut exit_hook_guard = BucketLoadExitHookGuard::new(on_worker_exit);
        self.send_task(Box::new(move |runner: &mut VisionEncoderRunner| {
            let _queued_task_guard = queued_task_guard;
            let load_outcome = {
                let needs_load = !runner.is_bucket_loaded(bucket_patches);
                let _active_guard =
                    ActiveWorkerBucketGuard::enter(&live_state, bucket_patches, needs_load);
                let result = runner.load_bucket(bucket_patches);
                live_state.sync_from_runner(runner);
                result
            };
            match &load_outcome {
                Ok(was_cold) => exit_hook_guard.run(Ok(*was_cold)),
                Err(error) => exit_hook_guard.run(Err(error)),
            }
        }))
    }

    /// Lock-free snapshot of `(active_bucket_patches, is_loading_bucket)` when
    /// the worker thread is currently loading or executing a bucket (#3794).
    #[must_use]
    pub fn active_worker_bucket(&self) -> Option<(u32, bool)> {
        let bucket = self
            .live_state
            .active_bucket_patches
            .load(Ordering::Acquire);
        if bucket == 0 {
            return None;
        }
        let is_loading = self
            .live_state
            .active_is_loading_bucket
            .load(Ordering::Acquire);
        Some((bucket, is_loading))
    }

    /// Ensures `bucket_patches` is loaded on the worker thread. Returns
    /// `Ok(true)` on a cold/disk load and `Ok(false)` on a warm hit.
    pub fn load_bucket(&self, bucket_patches: usize) -> Result<bool, DecoderRunError> {
        let live_state = Arc::clone(&self.live_state);
        self.run_sync(move |runner| {
            let needs_load = !runner.is_bucket_loaded(bucket_patches);
            let _active_guard =
                ActiveWorkerBucketGuard::enter(&live_state, bucket_patches, needs_load);
            let result = runner.load_bucket(bucket_patches);
            live_state.sync_from_runner(runner);
            result
        })?
    }

    /// Drops every resident patch-bucket Core ML handle on the worker thread.
    pub fn release_loaded_buckets(&self) -> usize {
        let live_state = Arc::clone(&self.live_state);
        self.run_sync(move |runner| {
            let released = runner.release_loaded_buckets();
            live_state.sync_from_runner(runner);
            released
        })
        .unwrap_or(0)
    }

    /// Runs `MLComputePlan` for `bucket_patches` on the worker thread and
    /// returns the count of operations placed off the Apple Neural Engine.
    pub fn operations_off_neural_engine_for_bucket(
        &self,
        bucket_patches: usize,
    ) -> Result<usize, DecoderRunError> {
        let live_state = Arc::clone(&self.live_state);
        self.run_sync(move |runner| {
            let result = runner.operations_off_neural_engine_for_bucket(bucket_patches);
            live_state.sync_from_runner(runner);
            result
        })?
    }

    fn run_sync<Output, Operation>(&self, operation: Operation) -> Result<Output, DecoderRunError>
    where
        Output: Send + 'static,
        Operation: FnOnce(&mut VisionEncoderRunner) -> Output + Send + 'static,
    {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_task(Box::new(move |runner: &mut VisionEncoderRunner| {
            let _ = reply_tx.send(operation(runner));
        }))?;
        reply_rx.recv().map_err(|_| {
            DecoderRunError::Vision("background ANE vision worker disconnected".to_owned())
        })
    }

    fn send_task(&self, task: VisionRunnerTask) -> Result<(), DecoderRunError> {
        self.command_tx
            .send(VisionWorkerCommand::Run(task))
            .map_err(|_| DecoderRunError::Vision("background ANE vision worker stopped".to_owned()))
    }
}

impl Drop for AsyncVisionEncoderRunner {
    fn drop(&mut self) {
        let _ = self.command_tx.send(VisionWorkerCommand::Shutdown);
        if let Some(worker_thread) = self.worker_thread.take() {
            let _ = worker_thread.join();
        }
    }
}

fn encode_image_on_worker(
    runner: &mut VisionEncoderRunner,
    live_state: &AsyncVisionLiveState,
    patch_rows_f32: &[f32],
    grid_height: usize,
    grid_width: usize,
) -> Result<AsyncVisionEncodeOutcome, DecoderRunError> {
    let actual_patches = grid_height.checked_mul(grid_width).ok_or_else(|| {
        DecoderRunError::Vision("image patch grid dimensions overflowed".to_owned())
    })?;
    let bucket_patches = runner.select_bucket_patches(actual_patches)?;
    let needs_load = !runner.is_bucket_loaded(bucket_patches);
    let active_guard = ActiveWorkerBucketGuard::enter(live_state, bucket_patches, needs_load);

    let load_started_at = Instant::now();
    let was_cold_bucket_load = runner.load_bucket(bucket_patches)?;
    live_state.sync_from_runner(runner);
    let bucket_load_ms = u64::try_from(load_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

    active_guard.mark_predicting();
    let predict_started_at = Instant::now();
    let row_major_fp16 = runner.encode_image_patches(patch_rows_f32, grid_height, grid_width)?;
    live_state.sync_from_runner(runner);
    let predict_ms = u64::try_from(predict_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(AsyncVisionEncodeOutcome {
        row_major_fp16,
        bucket_patches,
        was_cold_bucket_load,
        bucket_load_ms,
        predict_ms,
    })
}

fn run_vision_worker_loop(
    mut runner: VisionEncoderRunner,
    live_state: Arc<AsyncVisionLiveState>,
    command_rx: Receiver<VisionWorkerCommand>,
) {
    while let Ok(command) = command_rx.recv() {
        match command {
            VisionWorkerCommand::Run(task) => task(&mut runner),
            VisionWorkerCommand::Shutdown => {
                let _ = runner.release_loaded_buckets();
                live_state.sync_from_runner(&runner);
                break;
            }
        }
    }
}

#[cfg(test)]
#[path = "async_vision_encoder_runner_tests.rs"]
mod tests;
