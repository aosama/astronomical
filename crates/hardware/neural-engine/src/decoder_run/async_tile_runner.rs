//! Dedicated background Apple Neural Engine worker thread for zero-bubble
//! concurrent ANE + GPU overlap during Qwen4 prompt prefill (issue #3662).
//!
//! Spawning a new OS thread per decoder layer (`40–80` times per prompt chunk)
//! adds milliseconds of jitter. Keeping one persistent worker thread per
//! concurrent ANE runner wakes in microseconds, runs `CoreMlTiledSurfacePair`
//! tiles concurrently while Metal executes routed MoE experts or GDN/SDPA on
//! the GPU, and safely returns the caller's owned output buffer (`PooledFp16Slab`
//! or `Vec<u16>`).

// Passes raw read-only input slice pointer across thread boundary while the
// caller holds the backing `MlxArray` alive until `PendingAsyncTileJob::wait`
// (or `Drop`) joins the worker response.
#![allow(unsafe_code)]

use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use super::mixer_out_runner::{MixerOutRunner, MixerOutTileTimings};
use super::parallel_layer_loading::DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY;
use super::run_error::DecoderRunError;

/// Immutable host pointer into an already-evaluated MLX fp16 tile tensor.
#[derive(Clone, Copy)]
struct SendConstU16Slice {
    ptr: *const u16,
    len: usize,
}

// SAFETY: Read-only pointer into an evaluated unified-memory buffer whose
// owning `MlxArray` is retained inside `PendingAsyncTileJob` until completion.
unsafe impl Send for SendConstU16Slice {}

impl SendConstU16Slice {
    unsafe fn as_slice<'a>(self) -> &'a [u16] {
        // SAFETY: Caller guarantees `ptr..ptr+len` remains valid and immutable
        // until the completion channel signals.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

type RunnerTask = Box<dyn FnOnce(&mut MixerOutRunner) + Send>;

enum WorkerCommand {
    Run(RunnerTask),
    Shutdown,
}

/// Completion handle for one in-flight background ANE multi-tile execution.
///
/// Dropping this handle before calling [`Self::wait`] still blocks until the
/// background thread finishes reading the input slice so borrowed unified
/// memory can never dangle.
pub struct PendingAsyncTileJob<Guard, Output> {
    _input_guard: Guard,
    completion: Option<Receiver<Result<(Output, MixerOutTileTimings), DecoderRunError>>>,
}

impl<Guard, Output> PendingAsyncTileJob<Guard, Output> {
    /// Blocks until the background ANE tile execution finishes and returns its
    /// filled output buffer and microsecond timings.
    pub fn wait(mut self) -> Result<(Output, MixerOutTileTimings), DecoderRunError> {
        let Some(receiver) = self.completion.take() else {
            return Err(DecoderRunError::ConcurrentOverlap(
                "pending ANE job was already awaited".to_owned(),
            ));
        };
        receiver.recv().map_err(|_| {
            DecoderRunError::ConcurrentOverlap("background ANE worker disconnected".to_owned())
        })?
    }
}

impl<Guard, Output> Drop for PendingAsyncTileJob<Guard, Output> {
    fn drop(&mut self) {
        if let Some(receiver) = self.completion.take() {
            // Wait before dropping `_input_guard` so the worker thread cannot
            // read freed MLX buffer memory if the caller exits early via `?`.
            let _ = receiver.recv();
        }
    }
}

/// Persistent single-thread ANE executor wrapping one [`MixerOutRunner`].
pub struct AsyncTileRunner {
    command_tx: Sender<WorkerCommand>,
    worker_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for AsyncTileRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AsyncTileRunner")
            .field("active", &self.worker_thread.is_some())
            .finish()
    }
}

/// Layer index and raw fp16 input tile slice bounds for one async ANE job.
pub struct AsyncLayerTileInput {
    pub layer_index: usize,
    pub input_slice_ptr: *const u16,
    pub input_slice_len: usize,
    pub tile_count: usize,
}

impl AsyncTileRunner {
    /// Spawns a dedicated background thread owning `runner`.
    pub fn spawn(runner: MixerOutRunner, thread_name: &str) -> Result<Self, DecoderRunError> {
        let (command_tx, command_rx) = mpsc::channel::<WorkerCommand>();
        let handle = thread::Builder::new()
            .name(thread_name.to_owned())
            .spawn(move || run_worker_loop(runner, command_rx))
            .map_err(|error| {
                DecoderRunError::ConcurrentOverlap(format!(
                    "failed to spawn background ANE thread '{thread_name}': {error}"
                ))
            })?;
        Ok(Self {
            command_tx,
            worker_thread: Some(handle),
        })
    }

    /// Submits one multi-tile layer execution to run concurrently on ANE while
    /// the calling thread continues issuing Metal GPU work.
    ///
    /// # Safety
    /// `tile_input.input_slice_ptr..tile_input.input_slice_ptr + tile_input.input_slice_len`
    /// must remain valid, initialized, and immutable for the entire lifetime of
    /// `input_guard`.
    pub unsafe fn submit_layer_tiles<Guard, Output, SliceFn>(
        &self,
        tile_input: AsyncLayerTileInput,
        mut output_buffer: Output,
        as_mut_slice: SliceFn,
        input_guard: Guard,
    ) -> Result<PendingAsyncTileJob<Guard, Output>, DecoderRunError>
    where
        Output: Send + 'static,
        SliceFn: FnOnce(&mut Output) -> &mut [u16] + Send + 'static,
    {
        let (reply_tx, reply_rx) = mpsc::channel();
        let input_slice = SendConstU16Slice {
            ptr: tile_input.input_slice_ptr,
            len: tile_input.input_slice_len,
        };
        let layer_index = tile_input.layer_index;
        let tile_count = tile_input.tile_count;
        let task: RunnerTask = Box::new(move |runner: &mut MixerOutRunner| {
            // SAFETY: `PendingAsyncTileJob` keeps the backing buffer alive
            // until `reply_rx` is received on the caller thread.
            let slice = unsafe { input_slice.as_slice() };
            let outcome = runner
                .project_layer_fp16_tiles_into(
                    layer_index,
                    slice,
                    tile_count,
                    as_mut_slice(&mut output_buffer),
                )
                .map(|timings| (output_buffer, timings));
            let _ = reply_tx.send(outcome);
        });
        self.command_tx
            .send(WorkerCommand::Run(task))
            .map_err(|_| {
                DecoderRunError::ConcurrentOverlap("background ANE worker stopped".to_owned())
            })?;
        Ok(PendingAsyncTileJob {
            _input_guard: input_guard,
            completion: Some(reply_rx),
        })
    }

    /// Safe MLX bridge: validates `prepared_tiles` as evaluated row-contiguous
    /// `[tile_count, input_channels, tile_width]` `Float16`, transfers ownership
    /// into the completion handle's guard, and executes `layer_index` on the
    /// background ANE worker thread into `output_slab`.
    #[cfg(feature = "mlx-hand-off")]
    pub fn submit_evaluated_mlx_tiles(
        &self,
        layer_index: usize,
        prepared_tiles: mlx_bridge::MlxArray,
        input_channels: usize,
        tile_width: usize,
        tile_count: usize,
        output_slab: crate::page_aligned_fp16_pool::CheckedOutFp16Slab,
    ) -> Result<
        PendingAsyncTileJob<
            mlx_bridge::MlxArray,
            crate::page_aligned_fp16_pool::CheckedOutFp16Slab,
        >,
        DecoderRunError,
    > {
        let slice = crate::mlx_hand_off::evaluated_fp16_tile_slice(
            &prepared_tiles,
            tile_count,
            input_channels,
            tile_width,
        )
        .map_err(|error| DecoderRunError::ConcurrentOverlap(error.to_string()))?;
        let tile_input = AsyncLayerTileInput {
            layer_index,
            input_slice_ptr: slice.as_ptr(),
            input_slice_len: slice.len(),
            tile_count,
        };
        // SAFETY: `prepared_tiles` is moved into `PendingAsyncTileJob`'s guard
        // and remains immutable until `wait()` or `Drop` joins the worker reply.
        unsafe {
            self.submit_layer_tiles(
                tile_input,
                output_slab,
                |slab| slab.as_mut_slice(),
                prepared_tiles,
            )
        }
    }

    pub fn load_all_layers(&self) -> Result<(), DecoderRunError> {
        self.run_sync(MixerOutRunner::load_all_layers)?
    }

    /// Loads every layer using [`DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY`]
    /// worker threads while streaming monotonic progress ticks to the caller (#3691).
    pub fn load_all_layers_with_progress(
        &self,
        on_layer_loaded: impl FnMut(usize, usize),
    ) -> Result<(), DecoderRunError> {
        let concurrency = DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY;
        self.load_all_layers_parallel_with_progress(concurrency, on_layer_loaded)
    }

    /// Loads every layer using up to `max_concurrency` worker threads on the
    /// background ANE executor while streaming monotonic progress ticks back to
    /// the caller thread (#3691).
    pub fn load_all_layers_parallel_with_progress(
        &self,
        max_concurrency: usize,
        mut on_layer_loaded: impl FnMut(usize, usize),
    ) -> Result<(), DecoderRunError> {
        let (progress_tx, progress_rx) = mpsc::channel::<(usize, usize)>();
        let (reply_tx, reply_rx) = mpsc::channel::<Result<(), DecoderRunError>>();
        let task: RunnerTask = Box::new(move |runner: &mut MixerOutRunner| {
            let outcome = runner.load_all_layers_parallel_with_progress(
                max_concurrency,
                |completed, total| {
                    let _ = progress_tx.send((completed, total));
                },
            );
            drop(progress_tx);
            let _ = reply_tx.send(outcome);
        });
        self.command_tx
            .send(WorkerCommand::Run(task))
            .map_err(|_| {
                DecoderRunError::ConcurrentOverlap("background ANE worker stopped".to_owned())
            })?;
        while let Ok((completed, total)) = progress_rx.recv() {
            on_layer_loaded(completed, total);
        }
        reply_rx.recv().map_err(|_| {
            DecoderRunError::ConcurrentOverlap("background ANE worker disconnected".to_owned())
        })?
    }

    pub fn verify_layer_placement(
        &self,
        layer_index: usize,
    ) -> Result<(usize, bool), DecoderRunError> {
        self.run_sync(move |runner| runner.verify_layer_placement(layer_index))?
    }

    pub fn release_loaded_layers(&self) -> usize {
        self.run_sync(MixerOutRunner::release_loaded_layers)
            .unwrap_or(0)
    }

    #[must_use]
    pub fn loaded_layer_count(&self) -> usize {
        self.run_sync(|runner| runner.loaded_layer_count())
            .unwrap_or(0)
    }

    fn run_sync<T, F>(&self, operation: F) -> Result<T, DecoderRunError>
    where
        T: Send + 'static,
        F: FnOnce(&mut MixerOutRunner) -> T + Send + 'static,
    {
        let (reply_tx, reply_rx) = mpsc::channel();
        let task: RunnerTask = Box::new(move |runner: &mut MixerOutRunner| {
            let _ = reply_tx.send(operation(runner));
        });
        self.command_tx
            .send(WorkerCommand::Run(task))
            .map_err(|_| {
                DecoderRunError::ConcurrentOverlap("background ANE worker stopped".to_owned())
            })?;
        reply_rx.recv().map_err(|_| {
            DecoderRunError::ConcurrentOverlap("background ANE worker disconnected".to_owned())
        })
    }
}

impl Drop for AsyncTileRunner {
    fn drop(&mut self) {
        let _ = self.command_tx.send(WorkerCommand::Shutdown);
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

fn run_worker_loop(mut runner: MixerOutRunner, command_rx: Receiver<WorkerCommand>) {
    while let Ok(command) = command_rx.recv() {
        match command {
            WorkerCommand::Run(task) => task(&mut runner),
            WorkerCommand::Shutdown => {
                let _ = runner.release_loaded_layers();
                break;
            }
        }
    }
}

#[cfg(test)]
#[path = "async_tile_runner_tests.rs"]
mod tests;
