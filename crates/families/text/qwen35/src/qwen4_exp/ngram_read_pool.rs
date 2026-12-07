//! Persistent worker pool for concurrent SSD reads of Qwen4's n-gram table.
//!
//! Each decode token hashes into 16 n-gram heads spread across ~15 shards, and
//! a 3-token speculative verification window touches ~40 shards × 3 tensors
//! (~114 independent file ranges). Serializing those random `pread` calls at
//! queue depth 1 stalled cold verification steps by ~11.5 ms on Apple Silicon
//! NVMe. Keeping a persistent pool of worker threads eliminates per-step
//! thread creation overhead while driving NVMe at queue depth 32; the calling
//! thread also drains jobs directly so warm `macos_file_cache` hits finish
//! immediately without waiting for parked workers to wake up.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

use text_generation::execution_error::TextExecutionError;

use super::ngram_table::{NgramShard, append_selected_rows};

/// Total concurrent readers (background workers plus the calling thread) sized
/// to saturate Apple Silicon NVMe random-read queues on cold n-gram lookups.
pub(crate) const NGRAM_READ_CONCURRENCY: usize = 32;

/// Which SafeTensors table inside an `NgramShard` a read job fetches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NgramTensorKind {
    PackedRows,
    Scales,
    Biases,
}

/// One independent `(shard, tensor)` byte read for a batch of distinct rows.
#[derive(Clone, Debug)]
pub(crate) struct TensorReadJob {
    pub(crate) shard_index: usize,
    pub(crate) tensor_kind: NgramTensorKind,
    pub(crate) distinct_row_ids: Vec<usize>,
}

type JobOutputSlot = Mutex<Option<Result<Vec<u8>, TextExecutionError>>>;

struct ActiveBatch {
    shards: Arc<Vec<NgramShard>>,
    jobs: Vec<TensorReadJob>,
    next_job_index: AtomicUsize,
    remaining_jobs: AtomicUsize,
    outputs: Vec<JobOutputSlot>,
}

struct PoolState {
    generation: u64,
    active_batch: Option<Arc<ActiveBatch>>,
    is_shutting_down: bool,
}

struct SharedPool {
    state: Mutex<PoolState>,
    work_available: Condvar,
    batch_finished: Condvar,
}

/// Persistent thread pool for parallel `pread` execution over `NgramShard`s.
pub(crate) struct NgramReadPool {
    dispatch_lock: Mutex<()>,
    shared: Arc<SharedPool>,
    worker_handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for NgramReadPool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NgramReadPool")
            .field("worker_count", &self.worker_handles.len())
            .finish()
    }
}

impl NgramReadPool {
    /// Spawns `background_worker_count` persistent worker threads waiting on
    /// future n-gram read batches.
    pub(crate) fn new(background_worker_count: usize) -> Self {
        let shared = Arc::new(SharedPool {
            state: Mutex::new(PoolState {
                generation: 0,
                active_batch: None,
                is_shutting_down: false,
            }),
            work_available: Condvar::new(),
            batch_finished: Condvar::new(),
        });
        let mut worker_handles = Vec::with_capacity(background_worker_count);
        for worker_ordinal in 0..background_worker_count {
            let worker_shared = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(format!("astro-ngram-io-{worker_ordinal}"))
                .spawn(move || run_worker_loop(worker_shared));
            if let Ok(handle) = spawned {
                worker_handles.push(handle);
            }
        }
        Self {
            dispatch_lock: Mutex::new(()),
            shared,
            worker_handles,
        }
    }

    /// Executes `jobs` across the calling thread and persistent workers,
    /// returning one byte buffer per job in the original order.
    pub(crate) fn execute_jobs(
        &self,
        shards: &Arc<Vec<NgramShard>>,
        jobs: Vec<TensorReadJob>,
    ) -> Result<Vec<Vec<u8>>, TextExecutionError> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        if jobs.len() == 1 || self.worker_handles.is_empty() {
            return execute_jobs_inline(shards, &jobs);
        }
        let _dispatch_guard = lock_recover(&self.dispatch_lock);
        let batch = build_active_batch(shards, jobs);
        self.publish_batch(&batch);
        // The calling thread drains jobs alongside workers so warm
        // `macos_file_cache` batches finish immediately without waiting on
        // kernel thread wakeups.
        drain_active_batch(&batch, &self.shared);
        self.await_batch_completion(&batch);
        collect_batch_outputs(&batch)
    }

    fn publish_batch(&self, batch: &Arc<ActiveBatch>) {
        let workers_needed = batch.jobs.len().saturating_sub(1);
        {
            let mut state = lock_recover(&self.shared.state);
            state.active_batch = Some(Arc::clone(batch));
            state.generation = state.generation.wrapping_add(1);
        }
        if workers_needed >= self.worker_handles.len() {
            self.shared.work_available.notify_all();
        } else {
            for _ in 0..workers_needed {
                self.shared.work_available.notify_one();
            }
        }
    }

    fn await_batch_completion(&self, batch: &Arc<ActiveBatch>) {
        let mut state = lock_recover(&self.shared.state);
        while batch.remaining_jobs.load(Ordering::Acquire) > 0 {
            state = wait_recover(&self.shared.batch_finished, state);
        }
        state.active_batch = None;
    }
}

impl Drop for NgramReadPool {
    fn drop(&mut self) {
        {
            let mut state = lock_recover(&self.shared.state);
            state.is_shutting_down = true;
            state.active_batch = None;
        }
        self.shared.work_available.notify_all();
        for worker_handle in self.worker_handles.drain(..) {
            let _ = worker_handle.join();
        }
    }
}

fn build_active_batch(shards: &Arc<Vec<NgramShard>>, jobs: Vec<TensorReadJob>) -> Arc<ActiveBatch> {
    let job_count = jobs.len();
    let mut outputs = Vec::with_capacity(job_count);
    for _ in 0..job_count {
        outputs.push(Mutex::new(None));
    }
    Arc::new(ActiveBatch {
        shards: Arc::clone(shards),
        jobs,
        next_job_index: AtomicUsize::new(0),
        remaining_jobs: AtomicUsize::new(job_count),
        outputs,
    })
}

fn execute_jobs_inline(
    shards: &[NgramShard],
    jobs: &[TensorReadJob],
) -> Result<Vec<Vec<u8>>, TextExecutionError> {
    let mut tensor_buffers = Vec::with_capacity(jobs.len());
    for job in jobs {
        tensor_buffers.push(read_one_tensor_job(shards, job)?);
    }
    Ok(tensor_buffers)
}

fn run_worker_loop(shared: Arc<SharedPool>) {
    let mut last_seen_generation = 0_u64;
    loop {
        let maybe_batch = {
            let mut state = lock_recover(&shared.state);
            while !state.is_shutting_down && state.generation == last_seen_generation {
                state = wait_recover(&shared.work_available, state);
            }
            if state.is_shutting_down {
                return;
            }
            last_seen_generation = state.generation;
            state.active_batch.clone()
        };
        if let Some(active_batch) = maybe_batch {
            drain_active_batch(&active_batch, &shared);
        }
    }
}

fn drain_active_batch(batch: &ActiveBatch, shared: &SharedPool) {
    loop {
        let job_index = batch.next_job_index.fetch_add(1, Ordering::Relaxed);
        if job_index >= batch.jobs.len() {
            return;
        }
        let job_outcome = read_one_tensor_job(&batch.shards, &batch.jobs[job_index]);
        *lock_recover(&batch.outputs[job_index]) = Some(job_outcome);
        if batch.remaining_jobs.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Acquiring `shared.state` after the final decrement closes the
            // lost-wakeup window with `await_batch_completion`.
            let _state_guard = lock_recover(&shared.state);
            shared.batch_finished.notify_one();
        }
    }
}

fn collect_batch_outputs(batch: &ActiveBatch) -> Result<Vec<Vec<u8>>, TextExecutionError> {
    let mut tensor_buffers = Vec::with_capacity(batch.outputs.len());
    for output_slot in &batch.outputs {
        let job_outcome =
            lock_recover(output_slot)
                .take()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "n-gram read pool completed without filling every job slot",
                })?;
        tensor_buffers.push(job_outcome?);
    }
    Ok(tensor_buffers)
}

fn read_one_tensor_job(
    shards: &[NgramShard],
    job: &TensorReadJob,
) -> Result<Vec<u8>, TextExecutionError> {
    let shard = shards
        .get(job.shard_index)
        .ok_or(TextExecutionError::InvalidInput {
            description: "n-gram read job addressed an out-of-range shard",
        })?;
    let table = match job.tensor_kind {
        NgramTensorKind::PackedRows => &shard.packed_rows,
        NgramTensorKind::Scales => &shard.scales,
        NgramTensorKind::Biases => &shard.biases,
    };
    let mut destination =
        Vec::with_capacity(job.distinct_row_ids.len() * table.layout.row_byte_count);
    append_selected_rows(table, &job.distinct_row_ids, &mut destination)?;
    Ok(destination)
}

fn lock_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_recover<'guard, T>(
    condvar: &Condvar,
    guard: MutexGuard<'guard, T>,
) -> MutexGuard<'guard, T> {
    match condvar.wait(guard) {
        Ok(next_guard) => next_guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(test)]
#[path = "ngram_read_pool_tests.rs"]
mod ngram_read_pool_tests;
