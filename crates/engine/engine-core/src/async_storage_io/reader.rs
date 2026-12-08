//! Backend-neutral split `issue` / `finish` asynchronous block reader trait.

use std::fs::File;
use std::sync::Arc;

use super::error::StorageIoError;
use super::posix_pread_pool::PosixPendingBatch;
use super::types::{CompletedStorageBatch, StorageReadBatchPlan};

/// In-flight storage read batch returned immediately by [`AsyncBlockReader::issue`].
///
/// Dropping a `PendingStorageBatch` without calling [`AsyncBlockReader::finish`]
/// cancels any unstarted reads cleanly so failed or retried GPU layers never
/// leak buffers or stall workers.
pub struct PendingStorageBatch {
    pub(super) inner: PendingStorageBatchInner,
}

pub(super) enum PendingStorageBatchInner {
    Immediate(CompletedStorageBatch),
    PosixPool(PosixPendingBatch),
}

impl std::fmt::Debug for PendingStorageBatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            PendingStorageBatchInner::Immediate(completed) => formatter
                .debug_struct("PendingStorageBatch::Immediate")
                .field("byte_count", &completed.len())
                .finish(),
            PendingStorageBatchInner::PosixPool(pending) => formatter
                .debug_struct("PendingStorageBatch::PosixPool")
                .field("remaining_claims", &pending.remaining_claims())
                .finish(),
        }
    }
}

/// Asynchronous block reader separating non-blocking dispatch (`issue`) from
/// completion (`finish`) so storage I/O overlaps with concurrent GPU work.
pub trait AsyncBlockReader: Send + Sync {
    /// Validates `batch_plan`, dispatches all reads asynchronously, and returns
    /// immediately without waiting for storage completion.
    fn issue(
        &self,
        files: &Arc<Vec<File>>,
        batch_plan: StorageReadBatchPlan,
    ) -> Result<PendingStorageBatch, StorageIoError>;

    /// Waits for any still-in-flight reads in `pending` and returns the filled
    /// contiguous staging buffer.
    fn finish(&self, pending: PendingStorageBatch)
    -> Result<CompletedStorageBatch, StorageIoError>;

    /// Convenience helper running `issue` followed immediately by `finish`.
    fn execute(
        &self,
        files: &Arc<Vec<File>>,
        batch_plan: StorageReadBatchPlan,
    ) -> Result<CompletedStorageBatch, StorageIoError> {
        let pending = self.issue(files, batch_plan)?;
        self.finish(pending)
    }
}
