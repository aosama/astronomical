//! 4 KiB page-aligned cold block store for offloaded sparse
//! `astro_decoder_state_cache` blocks (Design 2, issue #3076).
//!
//! Stores each completed sparse KV block at an exact 4 KiB-aligned positional
//! offset (`4096 + file_slot * aligned_block_bytes`) so cold-block misses read
//! directly through `engine_core::async_storage_io::AsyncBlockReader` with zero
//! read amplification and no safetensors re-parsing.

mod bulk_write;
mod header;
mod store;

#[cfg(test)]
mod tests;

pub use bulk_write::ContiguousKvBlockBatch;
pub use header::{
    PAGED_KV_FORMAT_VERSION, PAGED_KV_HEADER_BYTES, PagedKvStoreError, PagedKvStoreHeader,
    align_up_to_storage_page,
};
pub use store::{CompletedPagedKvRead, PagedKvBlockId, PagedKvStore, PendingPagedKvRead};
