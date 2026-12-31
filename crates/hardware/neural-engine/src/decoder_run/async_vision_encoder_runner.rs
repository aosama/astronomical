//! Dedicated background Apple Neural Engine worker thread for overlapping
//! multi-image vision encoding with GPU prompt prefill (issue #3689).
//!
//! Moving `VisionEncoderRunner` onto one persistent background thread lets the
//! MLX owner thread run GPU prompt prefill for Span `k` while Apple `aned`
//! encodes Image `k + 1` concurrently, with zero `unsafe` code (owned patch
//! vectors move across the channel) and guaranteed drain-on-drop cleanup so
//! cancelled or failed requests never leave an ANE prediction running after
//! the caller releases its concurrency guard.

use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use super::run_error::DecoderRunError;
use super::vision_encoder_runner::VisionEncoderRunner;

type VisionRunnerTask = Box<dyn FnOnce(&mut VisionEncoderRunner) + Send>;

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

/// Completion handle for one in-flight background ANE vision encode.
///
/// Dropping this handle before calling [`Self::wait`] blocks until the
/// background worker finishes the active `VisionEncoderRunner` prediction so
/// outer `aned` exclusion guards never drop while a vision call is still
/// executing.
pub struct PendingAsyncVisionEncode {
    completion: Option<Receiver<Result<AsyncVisionEncodeOutcome, DecoderRunError>>>,
}

impl std::fmt::Debug for PendingAsyncVisionEncode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PendingAsyncVisionEncode")
            .field("pending", &self.completion.is_some())
            .finish()
    }
}

impl PendingAsyncVisionEncode {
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
            // Drain the worker response before returning so any outer ANE
            // exclusion latch stays held until Core ML exits `predict()`.
            let _ = completion_receiver.recv();
        }
    }
}

/// Persistent single-thread ANE vision executor owning one
/// [`VisionEncoderRunner`].
pub struct AsyncVisionEncoderRunner {
    command_tx: Sender<VisionWorkerCommand>,
    worker_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for AsyncVisionEncoderRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AsyncVisionEncoderRunner")
            .field("active", &self.worker_thread.is_some())
            .finish()
    }
}

impl AsyncVisionEncoderRunner {
    /// Spawns the dedicated `"ane-vision-encoder"` worker thread owning
    /// `runner`.
    pub fn spawn(runner: VisionEncoderRunner) -> Result<Self, DecoderRunError> {
        let (command_tx, command_rx) = mpsc::channel::<VisionWorkerCommand>();
        let worker_thread = thread::Builder::new()
            .name("ane-vision-encoder".to_owned())
            .spawn(move || run_vision_worker_loop(runner, command_rx))
            .map_err(|error| {
                DecoderRunError::Vision(format!(
                    "failed to spawn background ANE vision worker thread: {error}"
                ))
            })?;
        Ok(Self {
            command_tx,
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
        let (reply_tx, reply_rx) = mpsc::channel();
        self.send_task(Box::new(move |runner: &mut VisionEncoderRunner| {
            let outcome = encode_image_on_worker(runner, &patch_rows_f32, grid_height, grid_width);
            let _ = reply_tx.send(outcome);
        }))?;
        Ok(PendingAsyncVisionEncode {
            completion: Some(reply_rx),
        })
    }

    /// Number of patch-bucket Core ML programs currently held resident.
    #[must_use]
    pub fn loaded_bucket_count(&self) -> usize {
        self.run_sync(|runner| runner.loaded_bucket_count())
            .unwrap_or(0)
    }

    /// True when `bucket_patches` is already resident on the worker thread.
    #[must_use]
    pub fn is_bucket_loaded(&self, bucket_patches: usize) -> bool {
        self.run_sync(move |runner| runner.is_bucket_loaded(bucket_patches))
            .unwrap_or(false)
    }

    /// Ensures `bucket_patches` is loaded on the worker thread. Returns
    /// `Ok(true)` on a cold/disk load and `Ok(false)` on a warm hit.
    pub fn load_bucket(&self, bucket_patches: usize) -> Result<bool, DecoderRunError> {
        self.run_sync(move |runner| runner.load_bucket(bucket_patches))?
    }

    /// Drops every resident patch-bucket Core ML handle on the worker thread.
    pub fn release_loaded_buckets(&self) -> usize {
        self.run_sync(VisionEncoderRunner::release_loaded_buckets)
            .unwrap_or(0)
    }

    /// Runs `MLComputePlan` for `bucket_patches` on the worker thread and
    /// returns the count of operations placed off the Apple Neural Engine.
    pub fn operations_off_neural_engine_for_bucket(
        &self,
        bucket_patches: usize,
    ) -> Result<usize, DecoderRunError> {
        self.run_sync(move |runner| runner.operations_off_neural_engine_for_bucket(bucket_patches))?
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
    patch_rows_f32: &[f32],
    grid_height: usize,
    grid_width: usize,
) -> Result<AsyncVisionEncodeOutcome, DecoderRunError> {
    let actual_patches = grid_height.checked_mul(grid_width).ok_or_else(|| {
        DecoderRunError::Vision("image patch grid dimensions overflowed".to_owned())
    })?;
    let bucket_patches = runner.select_bucket_patches(actual_patches)?;
    let load_started_at = Instant::now();
    let was_cold_bucket_load = runner.load_bucket(bucket_patches)?;
    let bucket_load_ms = u64::try_from(load_started_at.elapsed().as_millis()).unwrap_or(u64::MAX);

    let predict_started_at = Instant::now();
    let row_major_fp16 = runner.encode_image_patches(patch_rows_f32, grid_height, grid_width)?;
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
    command_rx: Receiver<VisionWorkerCommand>,
) {
    while let Ok(command) = command_rx.recv() {
        match command {
            VisionWorkerCommand::Run(task) => task(&mut runner),
            VisionWorkerCommand::Shutdown => {
                let _ = runner.release_loaded_buckets();
                break;
            }
        }
    }
}

#[cfg(test)]
#[path = "async_vision_encoder_runner_tests.rs"]
mod tests;
