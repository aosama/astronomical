//! Persistent POSIX `pread` worker pool implementing split `issue` / `finish`
//! asynchronous block storage I/O in 100% safe Rust.
//!
//! Promoted from `qwen4_exp::ngram_read_pool` (issue #3076, Design 4):
//! - `issue` validates the batch plan, enqueues it onto persistent workers,
//!   and returns a `PendingStorageBatch` immediately so storage I/O overlaps
//!   with concurrent GPU execution (for example, Layer 0 executing while
//!   Layer 1's n-gram rows load).
//! - `finish` lets the calling thread assist draining remaining reads directly
//!   so warm `macos_file_cache` hits never wait for parked workers to wake up.
//! - Dropping a `PendingStorageBatch` without calling `finish` cancels
//!   unstarted reads cleanly.

use std::collections::VecDeque;
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

use super::error::StorageIoError;
use super::reader::{AsyncBlockReader, PendingStorageBatch, PendingStorageBatchInner};
use super::types::{CompletedStorageBatch, StorageReadBatchPlan, StorageReadRequest};

/// Default total concurrent readers (background workers plus caller assist)
/// sized to saturate Apple Silicon NVMe random-read queues.
pub const DEFAULT_POSIX_PREAD_CONCURRENCY: usize = 32;

/// Maximum reads claimed per atomic fetch on large batches (e.g., 512-token
/// n-gram prefill with thousands of intervals). Grouping up to 64 reads into
/// one contiguous worker allocation cuts allocator contention by 64x while
/// keeping hot shards balanced across all 32 workers.
const MAX_READS_PER_WORKER_CLAIM: usize = 64;

struct CompletedClaim {
    claim_start: usize,
    claim_end: usize,
    bytes: Vec<u8>,
}

struct ActiveStorageBatch {
    files: Arc<Vec<File>>,
    reads: Vec<StorageReadRequest>,
    total_destination_bytes: usize,
    reads_per_claim: usize,
    next_read_index: AtomicUsize,
    remaining_claims: AtomicUsize,
    is_cancelled: AtomicBool,
    completed_claims: Mutex<Vec<CompletedClaim>>,
    first_error: Mutex<Option<StorageIoError>>,
    completion_lock: Mutex<()>,
    completed_condvar: Condvar,
}

pub(super) struct PosixPendingBatch {
    batch: Arc<ActiveStorageBatch>,
    finished: bool,
}

impl PosixPendingBatch {
    pub(super) fn remaining_claims(&self) -> usize {
        self.batch.remaining_claims.load(Ordering::Acquire)
    }
}

impl Drop for PosixPendingBatch {
    fn drop(&mut self) {
        if !self.finished {
            self.batch.is_cancelled.store(true, Ordering::Release);
        }
    }
}

struct PoolQueueState {
    pending_batches: VecDeque<Arc<ActiveStorageBatch>>,
    is_shutting_down: bool,
}

struct SharedPreadPool {
    queue_state: Mutex<PoolQueueState>,
    work_available: Condvar,
}

/// Persistent thread pool for split `issue` / `finish` positional POSIX reads.
pub struct PosixPreadPool {
    shared: Arc<SharedPreadPool>,
    worker_handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for PosixPreadPool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PosixPreadPool")
            .field("worker_count", &self.worker_handles.len())
            .finish()
    }
}

impl PosixPreadPool {
    /// Spawns `background_worker_count` persistent worker threads waiting on
    /// future storage read batches. Passing `0` executes every batch inline on
    /// the calling thread during `issue`.
    #[must_use]
    pub fn new(background_worker_count: usize) -> Self {
        let shared = Arc::new(SharedPreadPool {
            queue_state: Mutex::new(PoolQueueState {
                pending_batches: VecDeque::new(),
                is_shutting_down: false,
            }),
            work_available: Condvar::new(),
        });
        let mut worker_handles = Vec::with_capacity(background_worker_count);
        for worker_ordinal in 0..background_worker_count {
            let worker_shared = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(format!("astro-storage-io-{worker_ordinal}"))
                .spawn(move || run_worker_loop(worker_shared));
            if let Ok(handle) = spawned {
                worker_handles.push(handle);
            }
        }
        Self {
            shared,
            worker_handles,
        }
    }

    /// Creates a pool sized for `DEFAULT_POSIX_PREAD_CONCURRENCY` concurrent
    /// readers (31 background workers plus caller assist).
    #[must_use]
    pub fn default_concurrency() -> Self {
        Self::new(DEFAULT_POSIX_PREAD_CONCURRENCY.saturating_sub(1))
    }

    fn enqueue_batch(&self, batch: &Arc<ActiveStorageBatch>) {
        let claim_count = batch.remaining_claims.load(Ordering::Relaxed);
        {
            let mut queue_state = lock_recover(&self.shared.queue_state);
            queue_state.pending_batches.push_back(Arc::clone(batch));
        }
        if claim_count >= self.worker_handles.len() {
            self.shared.work_available.notify_all();
        } else {
            for _ in 0..claim_count {
                self.shared.work_available.notify_one();
            }
        }
    }
}

impl AsyncBlockReader for PosixPreadPool {
    fn issue(
        &self,
        files: &Arc<Vec<File>>,
        batch_plan: StorageReadBatchPlan,
    ) -> Result<PendingStorageBatch, StorageIoError> {
        batch_plan.validate(files.len())?;
        if batch_plan.reads.is_empty() {
            return Ok(PendingStorageBatch {
                inner: PendingStorageBatchInner::Immediate(CompletedStorageBatch::from_bytes(
                    vec![0_u8; batch_plan.total_destination_bytes],
                )),
            });
        }
        if self.worker_handles.is_empty() {
            let completed = execute_batch_inline(files, &batch_plan)?;
            return Ok(PendingStorageBatch {
                inner: PendingStorageBatchInner::Immediate(completed),
            });
        }
        let batch = build_active_batch(files, batch_plan, self.worker_handles.len() + 1);
        self.enqueue_batch(&batch);
        Ok(PendingStorageBatch {
            inner: PendingStorageBatchInner::PosixPool(PosixPendingBatch {
                batch,
                finished: false,
            }),
        })
    }

    fn finish(
        &self,
        mut pending: PendingStorageBatch,
    ) -> Result<CompletedStorageBatch, StorageIoError> {
        match &mut pending.inner {
            PendingStorageBatchInner::Immediate(completed) => Ok(std::mem::take(completed)),
            PendingStorageBatchInner::PosixPool(posix_pending) => {
                // Caller assists draining remaining reads so warm
                // `macos_file_cache` batches complete without waiting on
                // parked worker wakeups.
                drain_batch(&posix_pending.batch);
                await_batch_completion(&posix_pending.batch)?;
                posix_pending.finished = true;
                if let Some(first_error) = lock_recover(&posix_pending.batch.first_error).take() {
                    return Err(first_error);
                }
                let claims =
                    std::mem::take(&mut *lock_recover(&posix_pending.batch.completed_claims));
                Ok(assemble_completed_batch(
                    posix_pending.batch.total_destination_bytes,
                    &posix_pending.batch.reads,
                    claims,
                ))
            }
        }
    }
}

impl Default for CompletedStorageBatch {
    fn default() -> Self {
        Self::from_bytes(Vec::new())
    }
}

impl Drop for PosixPreadPool {
    fn drop(&mut self) {
        {
            let mut queue_state = lock_recover(&self.shared.queue_state);
            queue_state.is_shutting_down = true;
            queue_state.pending_batches.clear();
        }
        self.shared.work_available.notify_all();
        for worker_handle in self.worker_handles.drain(..) {
            let _ = worker_handle.join();
        }
    }
}

fn build_active_batch(
    files: &Arc<Vec<File>>,
    batch_plan: StorageReadBatchPlan,
    total_concurrency: usize,
) -> Arc<ActiveStorageBatch> {
    let read_count = batch_plan.reads.len();
    let target_claims = total_concurrency.saturating_mul(4).max(1);
    let reads_per_claim = (read_count / target_claims).clamp(1, MAX_READS_PER_WORKER_CLAIM);
    let total_claims = read_count.div_ceil(reads_per_claim);
    Arc::new(ActiveStorageBatch {
        files: Arc::clone(files),
        reads: batch_plan.reads,
        total_destination_bytes: batch_plan.total_destination_bytes,
        reads_per_claim,
        next_read_index: AtomicUsize::new(0),
        remaining_claims: AtomicUsize::new(total_claims),
        is_cancelled: AtomicBool::new(false),
        completed_claims: Mutex::new(Vec::with_capacity(total_claims)),
        first_error: Mutex::new(None),
        completion_lock: Mutex::new(()),
        completed_condvar: Condvar::new(),
    })
}

fn execute_batch_inline(
    files: &[File],
    batch_plan: &StorageReadBatchPlan,
) -> Result<CompletedStorageBatch, StorageIoError> {
    let mut destination_bytes = vec![0_u8; batch_plan.total_destination_bytes];
    for read_request in &batch_plan.reads {
        if read_request.byte_count == 0 {
            continue;
        }
        let destination_slice = &mut destination_bytes[read_request.destination_offset_bytes
            ..read_request.destination_offset_bytes + read_request.byte_count];
        read_exact_at_offset(
            &files[read_request.file_id.0],
            destination_slice,
            read_request.file_offset_bytes,
        )
        .map_err(|source| StorageIoError::ReadFailed {
            file_id: read_request.file_id.0,
            file_offset_bytes: read_request.file_offset_bytes,
            byte_count: read_request.byte_count,
            source,
        })?;
    }
    Ok(CompletedStorageBatch::from_bytes(destination_bytes))
}

fn assemble_completed_batch(
    total_destination_bytes: usize,
    reads: &[StorageReadRequest],
    completed_claims: Vec<CompletedClaim>,
) -> CompletedStorageBatch {
    let mut destination_bytes = vec![0_u8; total_destination_bytes];
    for claim in completed_claims {
        let mut source_cursor = 0_usize;
        for read_request in &reads[claim.claim_start..claim.claim_end] {
            if read_request.byte_count == 0 {
                continue;
            }
            let source_end = source_cursor + read_request.byte_count;
            let destination_end = read_request.destination_offset_bytes + read_request.byte_count;
            destination_bytes[read_request.destination_offset_bytes..destination_end]
                .copy_from_slice(&claim.bytes[source_cursor..source_end]);
            source_cursor = source_end;
        }
    }
    CompletedStorageBatch::from_bytes(destination_bytes)
}

fn run_worker_loop(shared: Arc<SharedPreadPool>) {
    loop {
        let maybe_batch = next_available_batch(&shared);
        let Some(active_batch) = maybe_batch else {
            return;
        };
        drain_batch(&active_batch);
    }
}

fn next_available_batch(shared: &SharedPreadPool) -> Option<Arc<ActiveStorageBatch>> {
    let mut queue_state = lock_recover(&shared.queue_state);
    loop {
        while let Some(front_batch) = queue_state.pending_batches.front() {
            let exhausted = front_batch.next_read_index.load(Ordering::Relaxed)
                >= front_batch.reads.len()
                || front_batch.is_cancelled.load(Ordering::Acquire);
            if exhausted {
                queue_state.pending_batches.pop_front();
            } else {
                return Some(Arc::clone(front_batch));
            }
        }
        if queue_state.is_shutting_down {
            return None;
        }
        queue_state = wait_recover(&shared.work_available, queue_state);
    }
}

fn drain_batch(batch: &ActiveStorageBatch) {
    loop {
        let claim_start = batch
            .next_read_index
            .fetch_add(batch.reads_per_claim, Ordering::Relaxed);
        if claim_start >= batch.reads.len() {
            return;
        }
        let claim_end = (claim_start + batch.reads_per_claim).min(batch.reads.len());
        if !batch.is_cancelled.load(Ordering::Acquire) {
            execute_claimed_range(batch, claim_start, claim_end);
        }
        if batch.remaining_claims.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Acquiring `completion_lock` after the final decrement closes the
            // lost-wakeup window with `await_batch_completion`.
            let _completion_guard = lock_recover(&batch.completion_lock);
            batch.completed_condvar.notify_all();
        }
    }
}

fn execute_claimed_range(batch: &ActiveStorageBatch, claim_start: usize, claim_end: usize) {
    let claimed_reads = &batch.reads[claim_start..claim_end];
    let mut total_claim_bytes = 0_usize;
    for read_request in claimed_reads {
        total_claim_bytes += read_request.byte_count;
    }
    if total_claim_bytes == 0 {
        return;
    }
    let mut claim_bytes = vec![0_u8; total_claim_bytes];
    let mut write_cursor = 0_usize;
    for read_request in claimed_reads {
        if read_request.byte_count == 0 {
            continue;
        }
        let write_end = write_cursor + read_request.byte_count;
        if let Err(source) = read_exact_at_offset(
            &batch.files[read_request.file_id.0],
            &mut claim_bytes[write_cursor..write_end],
            read_request.file_offset_bytes,
        ) {
            record_first_error(batch, read_request, source);
            return;
        }
        write_cursor = write_end;
    }
    lock_recover(&batch.completed_claims).push(CompletedClaim {
        claim_start,
        claim_end,
        bytes: claim_bytes,
    });
}

fn record_first_error(
    batch: &ActiveStorageBatch,
    read_request: &StorageReadRequest,
    source: std::io::Error,
) {
    let mut first_error = lock_recover(&batch.first_error);
    if first_error.is_none() {
        *first_error = Some(StorageIoError::ReadFailed {
            file_id: read_request.file_id.0,
            file_offset_bytes: read_request.file_offset_bytes,
            byte_count: read_request.byte_count,
            source,
        });
    }
}

fn await_batch_completion(batch: &ActiveStorageBatch) -> Result<(), StorageIoError> {
    let mut completion_guard = lock_recover(&batch.completion_lock);
    while batch.remaining_claims.load(Ordering::Acquire) > 0 {
        completion_guard = wait_recover(&batch.completed_condvar, completion_guard);
    }
    let remaining_reads = batch.remaining_claims.load(Ordering::Acquire);
    if remaining_reads != 0 {
        return Err(StorageIoError::IncompleteBatch { remaining_reads });
    }
    Ok(())
}

fn read_exact_at_offset(
    file: &File,
    destination_slice: &mut [u8],
    file_offset_bytes: u64,
) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(destination_slice, file_offset_bytes)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut remaining_slice = destination_slice;
        let mut current_offset_bytes = file_offset_bytes;
        while !remaining_slice.is_empty() {
            match file.seek_read(remaining_slice, current_offset_bytes) {
                Ok(0) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer from positional file read",
                    ));
                }
                Ok(bytes_read) => {
                    remaining_slice = &mut remaining_slice[bytes_read..];
                    current_offset_bytes += bytes_read as u64;
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, destination_slice, file_offset_bytes);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positional file reads are unsupported on this platform",
        ))
    }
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
