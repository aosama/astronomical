//! Contiguous 4 KiB-aligned bulk writer for `PagedKvStore`.
//!
//! Post-prefill offload writes tens of thousands of completed blocks per layer
//! (e.g. ~148K blocks across 10 layers at 475K context). Packing consecutive
//! slots into a bounded 4 MiB staging buffer avoids per-block `Vec<u8>` heap
//! allocations, multi-GB background queue spikes, and per-block `pwrite`
//! syscall storms while still supporting arbitrary non-contiguous slot reuse.

use std::fs::File;
use std::os::unix::fs::FileExt;

use super::header::{PagedKvStoreError, PagedKvStoreHeader};
use super::store::PagedKvBlockId;

/// Upper bound for the reusable bulk-write staging buffer (`4 MiB`), large
/// enough to saturate NVMe sequential write bandwidth with minimal RAM cost.
const BULK_WRITE_STAGING_TARGET_BYTES: usize = 4 * 1_024 * 1_024;

/// Borrowed contiguous K/V byte buffers for bulk-writing a contiguous block
/// range belonging to one sparse full-attention decoder layer.
#[derive(Clone, Copy, Debug)]
pub struct ContiguousKvBlockBatch<'a> {
    pub layer_index: u16,
    pub first_block_id: u32,
    pub block_count: usize,
    pub keys_bytes: &'a [u8],
    pub key_block_bytes: usize,
    pub values_bytes: &'a [u8],
    pub value_block_bytes: usize,
}

fn validate_slice_byte_len(
    actual_bytes: &[u8],
    block_count: usize,
    per_block_bytes: usize,
    overflow_description: &'static str,
) -> Result<(), PagedKvStoreError> {
    let expected_bytes =
        block_count
            .checked_mul(per_block_bytes)
            .ok_or(PagedKvStoreError::InvalidHeader {
                description: overflow_description,
            })?;
    if actual_bytes.len() != expected_bytes {
        return Err(PagedKvStoreError::BlockPayloadSizeMismatch {
            actual_bytes: actual_bytes.len(),
            expected_bytes,
        });
    }
    Ok(())
}

pub(super) fn validate_contiguous_kv_batch(
    header: PagedKvStoreHeader,
    batch: ContiguousKvBlockBatch<'_>,
) -> Result<(), PagedKvStoreError> {
    let expected_payload_bytes = header.payload_bytes_per_block as usize;
    let combined_block_bytes = batch
        .key_block_bytes
        .saturating_add(batch.value_block_bytes);
    if combined_block_bytes != expected_payload_bytes {
        return Err(PagedKvStoreError::BlockPayloadSizeMismatch {
            actual_bytes: combined_block_bytes,
            expected_bytes: expected_payload_bytes,
        });
    }
    validate_slice_byte_len(
        batch.keys_bytes,
        batch.block_count,
        batch.key_block_bytes,
        "bulk key buffer length overflowed usize",
    )?;
    validate_slice_byte_len(
        batch.values_bytes,
        batch.block_count,
        batch.value_block_bytes,
        "bulk value buffer length overflowed usize",
    )?;
    if batch.block_count > 0 {
        let last_offset =
            u32::try_from(batch.block_count - 1).map_err(|_| PagedKvStoreError::InvalidHeader {
                description: "bulk block count overflowed u32 block_id",
            })?;
        batch
            .first_block_id
            .checked_add(last_offset)
            .ok_or(PagedKvStoreError::InvalidHeader {
                description: "bulk block_id range overflowed u32",
            })?;
    }
    Ok(())
}

/// Packs each `(block_id, file_slot)` in `committed_slots` into a bounded 4 MiB
/// aligned staging buffer and flushes consecutive file-slot runs with single
/// sequential `write_all_at` syscalls.
pub(super) fn write_aligned_kv_runs(
    file: &File,
    header: PagedKvStoreHeader,
    batch: ContiguousKvBlockBatch<'_>,
    committed_slots: &[(PagedKvBlockId, u64)],
) -> Result<(), PagedKvStoreError> {
    if committed_slots.is_empty() {
        return Ok(());
    }
    let aligned_block_bytes = header.aligned_block_bytes as usize;
    let payload_bytes_per_block = header.payload_bytes_per_block as usize;
    let max_blocks_per_run = (BULK_WRITE_STAGING_TARGET_BYTES / aligned_block_bytes)
        .max(1)
        .min(committed_slots.len());
    let mut staging_buffer = vec![0_u8; max_blocks_per_run * aligned_block_bytes];
    let mut run_start_slot = committed_slots[0].1;
    let mut run_block_count = 0_usize;

    for (block_offset, &(_block_id, file_slot)) in committed_slots.iter().enumerate() {
        let expected_next_slot = run_start_slot.saturating_add(run_block_count as u64);
        let needs_flush = run_block_count == max_blocks_per_run
            || (run_block_count > 0 && file_slot != expected_next_slot);
        if needs_flush {
            flush_staged_run(
                file,
                header,
                run_start_slot,
                &staging_buffer[..run_block_count * aligned_block_bytes],
            )?;
            run_start_slot = file_slot;
            run_block_count = 0;
        }
        if run_block_count == 0 {
            run_start_slot = file_slot;
        }
        let slot_start = run_block_count * aligned_block_bytes;
        let key_start = block_offset * batch.key_block_bytes;
        let value_start = block_offset * batch.value_block_bytes;
        staging_buffer[slot_start..slot_start + batch.key_block_bytes]
            .copy_from_slice(&batch.keys_bytes[key_start..key_start + batch.key_block_bytes]);
        let value_dst_start = slot_start + batch.key_block_bytes;
        staging_buffer[value_dst_start..value_dst_start + batch.value_block_bytes].copy_from_slice(
            &batch.values_bytes[value_start..value_start + batch.value_block_bytes],
        );
        if payload_bytes_per_block < aligned_block_bytes {
            staging_buffer[slot_start + payload_bytes_per_block..slot_start + aligned_block_bytes]
                .fill(0);
        }
        run_block_count += 1;
    }

    if run_block_count > 0 {
        flush_staged_run(
            file,
            header,
            run_start_slot,
            &staging_buffer[..run_block_count * aligned_block_bytes],
        )?;
    }
    Ok(())
}

fn flush_staged_run(
    file: &File,
    header: PagedKvStoreHeader,
    run_start_slot: u64,
    run_bytes: &[u8],
) -> Result<(), PagedKvStoreError> {
    let offset =
        header
            .byte_offset_for_slot(run_start_slot)
            .ok_or(PagedKvStoreError::InvalidHeader {
                description: "bulk write file slot offset overflowed u64",
            })?;
    file.write_all_at(run_bytes, offset)
        .map_err(|source| PagedKvStoreError::Io {
            operation: "bulk write 4 KiB-aligned cold KV blocks",
            source,
        })
}
