//! Backend-neutral split `issue` / `finish` asynchronous block storage I/O
//! (issue #3076, Design 4).
//!
//! Shared across Qwen4 n-gram shard reads, paged sparse KV cold-block reads,
//! and future lookahead storage prefetches so NVMe queue depth, 4 KiB
//! alignment validation, and direct-into-buffer reads live in one place.

mod error;
mod macos_nocache;
mod posix_pread_pool;
mod reader;
mod types;

pub use error::StorageIoError;
pub use macos_nocache::{
    enable_direct_storage_read_bypassing_macos_file_cache,
    open_independent_direct_read_file_bypassing_macos_file_cache,
};
pub use posix_pread_pool::{DEFAULT_POSIX_PREAD_CONCURRENCY, PosixPreadPool};
pub use reader::{AsyncBlockReader, PendingStorageBatch};
pub use types::{
    CompletedStorageBatch, STORAGE_PAGE_ALIGNMENT_BYTES, StorageFileId, StorageReadAlignment,
    StorageReadBatchPlan, StorageReadRequest,
};

#[cfg(test)]
mod tests;
