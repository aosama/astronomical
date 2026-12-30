use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::astro_decoder_state_cache::sparse_kv_pool::{ColdBlockFetch, SparseKvBlockKey};
use crate::async_storage_io::PosixPreadPool;

use super::{
    ContiguousKvBlockBatch, PAGED_KV_HEADER_BYTES, PagedKvBlockId, PagedKvStore, PagedKvStoreError,
    PagedKvStoreHeader, align_up_to_storage_page,
};

static TEST_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_store_path(label: &str) -> PathBuf {
    let unique = TEST_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "astro_paged_kv_store_{label}_{}_{unique}.pkv",
        std::process::id()
    ))
}

fn qwen4_8kib_header() -> PagedKvStoreHeader {
    PagedKvStoreHeader::new(8_192, 8_192, 10, 2, 4, 256, 2).expect("valid Qwen4 8 KiB header")
}

fn deterministic_block_payload(layer_index: u16, block_id: u32, byte_len: usize) -> Vec<u8> {
    let seed = (u64::from(layer_index) << 32) ^ u64::from(block_id);
    let mut payload = Vec::with_capacity(byte_len);
    for byte_index in 0..byte_len {
        let mixed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(byte_index as u64);
        payload.push((mixed >> 24) as u8);
    }
    payload
}

#[test]
fn should_reject_unaligned_headers_corrupt_checksums_missing_blocks_and_bad_payload_sizes() {
    assert_eq!(align_up_to_storage_page(0), None);
    assert_eq!(align_up_to_storage_page(1), Some(4_096));
    assert_eq!(align_up_to_storage_page(4_096), Some(4_096));
    assert_eq!(align_up_to_storage_page(8_192), Some(8_192));

    assert!(matches!(
        PagedKvStoreHeader::new(4_096, 4_000, 10, 2, 4, 256, 2),
        Err(PagedKvStoreError::InvalidHeader { .. })
    ));
    assert!(matches!(
        PagedKvStoreHeader::new(8_193, 8_192, 10, 2, 4, 256, 2),
        Err(PagedKvStoreError::InvalidHeader { .. })
    ));

    let valid_page = qwen4_8kib_header().encode_page();
    let mut bad_magic = valid_page;
    bad_magic[0] ^= 0xFF;
    assert!(matches!(
        PagedKvStoreHeader::decode_page(&bad_magic),
        Err(PagedKvStoreError::InvalidMagic)
    ));

    let mut bad_crc = valid_page;
    bad_crc[12] ^= 0x01;
    assert!(matches!(
        PagedKvStoreHeader::decode_page(&bad_crc),
        Err(PagedKvStoreError::HeaderChecksumMismatch { .. })
    ));

    // v1 headers must report UnsupportedFormatVersion before CRC check.
    let mut legacy_v1 = valid_page;
    legacy_v1[8..12].copy_from_slice(&1_u32.to_le_bytes());
    assert!(matches!(
        PagedKvStoreHeader::decode_page(&legacy_v1),
        Err(PagedKvStoreError::UnsupportedFormatVersion {
            found_version: 1,
            expected_version: 2,
        })
    ));

    // v2 header round-trips kv_format_id 0..=3 and rejects unknown ids (> 3).
    for kv_format_id in 0..=3_u32 {
        let tagged = qwen4_8kib_header().with_kv_format_id(kv_format_id);
        let decoded = PagedKvStoreHeader::decode_page(&tagged.encode_page()).expect("v2 decode");
        assert_eq!(decoded.kv_format_id, kv_format_id);
    }
    let bad_format_page = qwen4_8kib_header().with_kv_format_id(99).encode_page();
    assert!(matches!(
        PagedKvStoreHeader::decode_page(&bad_format_page),
        Err(PagedKvStoreError::InvalidHeader { .. })
    ));

    let path = temp_store_path("negative");
    let mut store = PagedKvStore::create(&path, qwen4_8kib_header()).unwrap();
    let reader = PosixPreadPool::new(4);

    let wrong_size = store.write_block_sync(
        PagedKvBlockId {
            layer_index: 0,
            block_id: 0,
        },
        &[0_u8; 4_096],
    );
    assert!(matches!(
        wrong_size,
        Err(PagedKvStoreError::BlockPayloadSizeMismatch {
            actual_bytes: 4_096,
            expected_bytes: 8_192,
        })
    ));

    let missing_fetch = ColdBlockFetch {
        block_key: SparseKvBlockKey {
            request_generation: 1,
            layer_index: 3,
            block_id: 99,
        },
        physical_slot_id: 0,
    };
    assert!(matches!(
        store.issue_reads(&reader, &[missing_fetch]),
        Err(PagedKvStoreError::MissingBlock {
            layer_index: 3,
            block_id: 99,
        })
    ));

    drop(store);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn should_recover_cleanly_from_partial_trailing_write_and_handle_padded_and_empty_batches() {
    let path = temp_store_path("recovery");
    // Non-4KiB payload (3,000 B) padded up to one 4 KiB page.
    let aligned_bytes = align_up_to_storage_page(3_000).unwrap() as u32;
    let header = PagedKvStoreHeader::new(3_000, aligned_bytes, 4, 1, 4, 128, 2).unwrap();
    let reader = PosixPreadPool::new(4);

    let block_id = PagedKvBlockId {
        layer_index: 1,
        block_id: 7,
    };
    let expected_payload = deterministic_block_payload(1, 7, 3_000);
    let slot_map = {
        let mut store = PagedKvStore::create(&path, header).unwrap();
        store.write_block_sync(block_id, &expected_payload).unwrap();
        let empty_pending = store.issue_reads(&reader, &[]).unwrap();
        let empty_done = store.finish_reads(&reader, empty_pending).unwrap();
        assert!(empty_done.payload_slices().is_empty());
        store.block_slot_map().clone()
    };

    // Simulate a crash mid-write by appending 777 stray bytes past slot 0.
    {
        let mut raw_file = OpenOptions::new().append(true).open(&path).unwrap();
        raw_file.write_all(&[0xAB_u8; 777]).unwrap();
    }

    let reopened = PagedKvStore::open_existing(&path, slot_map).unwrap();
    let recovered_len = std::fs::metadata(&path).unwrap().len();
    assert_eq!(
        recovered_len,
        (PAGED_KV_HEADER_BYTES + aligned_bytes as usize) as u64
    );

    let fetch = ColdBlockFetch {
        block_key: SparseKvBlockKey {
            request_generation: 1,
            layer_index: 1,
            block_id: 7,
        },
        physical_slot_id: 2,
    };
    let pending = reopened.issue_reads(&reader, &[fetch]).unwrap();
    let completed = reopened.finish_reads(&reader, pending).unwrap();
    assert_eq!(
        completed.payload_slices(),
        vec![expected_payload.as_slice()]
    );

    drop(reopened);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn should_concurrently_flush_and_read_64_blocks_bit_exact_with_4kib_alignment() {
    let path = temp_store_path("concurrent64");
    let header = qwen4_8kib_header();
    let mut store = PagedKvStore::create(&path, header).unwrap();
    let reader = PosixPreadPool::new(8);

    let mut expected_payloads = Vec::with_capacity(64);
    let mut fetches = Vec::with_capacity(64);
    for block_index in 0..64_u32 {
        let layer_index = (block_index % 10) as u16;
        let payload = deterministic_block_payload(layer_index, block_index, 8_192);
        let slot = store
            .enqueue_block_flush(
                PagedKvBlockId {
                    layer_index,
                    block_id: block_index,
                },
                payload.clone(),
            )
            .unwrap();
        assert_eq!(
            header.byte_offset_for_slot(slot).unwrap() % 4_096,
            0,
            "every cold KV slot must align to 4 KiB"
        );
        expected_payloads.push(payload);
        fetches.push(ColdBlockFetch {
            block_key: SparseKvBlockKey {
                request_generation: 1,
                layer_index,
                block_id: block_index,
            },
            physical_slot_id: block_index,
        });
    }

    // Read immediately while background flusher may still have queued items.
    let pending_early = store.issue_reads(&reader, &fetches).unwrap();
    let completed_early = store.finish_reads(&reader, pending_early).unwrap();
    for (index, actual_slice) in completed_early.payload_slices().iter().enumerate() {
        assert_eq!(*actual_slice, expected_payloads[index].as_slice());
    }

    // Drain background flusher and verify every block comes back bit-exact from SSD.
    store.flush_background_writes().unwrap();
    let pending_ssd = store.issue_reads(&reader, &fetches).unwrap();
    let completed_ssd = store.finish_reads(&reader, pending_ssd).unwrap();
    for (index, actual_slice) in completed_ssd.payload_slices().iter().enumerate() {
        assert_eq!(*actual_slice, expected_payloads[index].as_slice());
    }

    // Verify raw file slot 0 begins at exact offset 4096.
    let raw_file = std::fs::File::open(&path).unwrap();
    let mut slot0_bytes = vec![0_u8; 8_192];
    raw_file
        .read_exact_at(&mut slot0_bytes, PAGED_KV_HEADER_BYTES as u64)
        .unwrap();
    assert_eq!(slot0_bytes, expected_payloads[0]);

    drop(store);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn should_coalesce_duplicate_queued_block_overwrites_and_keep_flusher_alive() {
    let path = temp_store_path("overwrite_coalesce");
    let header = qwen4_8kib_header();
    let mut store = PagedKvStore::create(&path, header).unwrap();
    let reader = PosixPreadPool::new(4);

    let block_a = PagedKvBlockId {
        layer_index: 2,
        block_id: 5,
    };
    let block_b = PagedKvBlockId {
        layer_index: 2,
        block_id: 6,
    };
    let stale_payload = vec![0x11_u8; 8_192];
    let fresh_payload = deterministic_block_payload(2, 5, 8_192);
    let follow_up_payload = deterministic_block_payload(2, 6, 8_192);

    store.enqueue_block_flush(block_a, stale_payload).unwrap();
    store
        .enqueue_block_flush(block_a, fresh_payload.clone())
        .unwrap();
    store
        .enqueue_block_flush(block_b, follow_up_payload.clone())
        .unwrap();
    store.flush_background_writes().unwrap();

    let fetches = [
        ColdBlockFetch {
            block_key: SparseKvBlockKey {
                request_generation: 1,
                layer_index: 2,
                block_id: 5,
            },
            physical_slot_id: 0,
        },
        ColdBlockFetch {
            block_key: SparseKvBlockKey {
                request_generation: 1,
                layer_index: 2,
                block_id: 6,
            },
            physical_slot_id: 1,
        },
    ];
    let pending = store.issue_reads(&reader, &fetches).unwrap();
    let completed = store.finish_reads(&reader, pending).unwrap();
    assert_eq!(
        completed.payload_slices(),
        vec![fresh_payload.as_slice(), follow_up_payload.as_slice()]
    );

    drop(store);
    let _ = std::fs::remove_file(&path);
}

fn build_deterministic_kv_buffers(
    layer_index: u16,
    block_count: usize,
    key_block_bytes: usize,
    value_block_bytes: usize,
) -> (Vec<u8>, Vec<u8>) {
    let payload_bytes = key_block_bytes + value_block_bytes;
    let mut keys_bytes = Vec::with_capacity(block_count * key_block_bytes);
    let mut values_bytes = Vec::with_capacity(block_count * value_block_bytes);
    for block_offset in 0..block_count {
        let combined = deterministic_block_payload(layer_index, block_offset as u32, payload_bytes);
        keys_bytes.extend_from_slice(&combined[..key_block_bytes]);
        values_bytes.extend_from_slice(&combined[key_block_bytes..]);
    }
    (keys_bytes, values_bytes)
}

fn fetch_sample_blocks(
    store: &PagedKvStore,
    reader: &PosixPreadPool,
    layer_index: u16,
    sample_blocks: &[u32],
) -> Vec<Vec<u8>> {
    let fetches: Vec<ColdBlockFetch> = sample_blocks
        .iter()
        .enumerate()
        .map(|(slot_idx, &block_id)| ColdBlockFetch {
            block_key: SparseKvBlockKey {
                request_generation: 1,
                layer_index,
                block_id,
            },
            physical_slot_id: slot_idx as u32,
        })
        .collect();
    let pending = store.issue_reads(reader, &fetches).unwrap();
    let completed = store.finish_reads(reader, pending).unwrap();
    completed
        .payload_slices()
        .into_iter()
        .map(|slice| slice.to_vec())
        .collect()
}

#[test]
fn should_bulk_write_contiguous_kv_blocks_across_multi_run_staging_and_padded_slots() {
    let path = temp_store_path("bulk_write_positive");
    // 6,000-byte payload (3,500 K + 2,500 V) padded to 8,192 bytes (2 pages),
    // with 600 blocks (~4.9 MiB on disk) exceeding the 4 MiB staging buffer.
    let key_block_bytes = 3_500_usize;
    let value_block_bytes = 2_500_usize;
    let payload_bytes = key_block_bytes + value_block_bytes;
    let aligned_bytes = align_up_to_storage_page(payload_bytes).unwrap() as u32;
    let header = PagedKvStoreHeader::new(payload_bytes as u32, aligned_bytes, 4, 2, 4, 64, 2)
        .expect("valid header");
    let block_count = 600_usize;
    let (keys_bytes, values_bytes) =
        build_deterministic_kv_buffers(1, block_count, key_block_bytes, value_block_bytes);

    let reader = PosixPreadPool::new(4);
    let slot_map = {
        let mut store = PagedKvStore::create(&path, header).unwrap();
        // Boundary: empty batch is a safe no-op.
        store
            .write_contiguous_kv_blocks_sync(ContiguousKvBlockBatch {
                layer_index: 1,
                first_block_id: 0,
                block_count: 0,
                keys_bytes: &[],
                key_block_bytes,
                values_bytes: &[],
                value_block_bytes,
            })
            .unwrap();
        assert_eq!(store.stored_block_count(), 0);

        store
            .write_contiguous_kv_blocks_sync(ContiguousKvBlockBatch {
                layer_index: 1,
                first_block_id: 0,
                block_count,
                keys_bytes: &keys_bytes,
                key_block_bytes,
                values_bytes: &values_bytes,
                value_block_bytes,
            })
            .unwrap();
        assert_eq!(store.stored_block_count(), block_count);

        // Non-contiguous overwrite boundary after an async queued block.
        store
            .enqueue_block_flush(
                PagedKvBlockId {
                    layer_index: 1,
                    block_id: 700,
                },
                deterministic_block_payload(1, 700, payload_bytes),
            )
            .unwrap();
        store
            .write_contiguous_kv_blocks_sync(ContiguousKvBlockBatch {
                layer_index: 1,
                first_block_id: 0,
                block_count: 1,
                keys_bytes: &vec![0xAA_u8; key_block_bytes],
                key_block_bytes,
                values_bytes: &vec![0xBB_u8; value_block_bytes],
                value_block_bytes,
            })
            .unwrap();
        store.block_slot_map().clone()
    };

    let reopened = PagedKvStore::open_existing(&path, slot_map).unwrap();
    let sample_blocks = [0_u32, 1, 511, 512, 599];
    let fetched = fetch_sample_blocks(&reopened, &reader, 1, &sample_blocks);
    let mut expected_block_0 = vec![0xAA_u8; key_block_bytes];
    expected_block_0.extend_from_slice(&vec![0xBB_u8; value_block_bytes]);
    assert_eq!(fetched[0], expected_block_0);
    for (sample_pos, &block_id) in sample_blocks.iter().enumerate().skip(1) {
        assert_eq!(
            fetched[sample_pos],
            deterministic_block_payload(1, block_id, payload_bytes)
        );
    }

    drop(reopened);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn should_reject_invalid_contiguous_kv_batch_sizes_and_block_id_overflow() {
    let path = temp_store_path("bulk_write_negative");
    let mut store = PagedKvStore::create(&path, qwen4_8kib_header()).unwrap();

    // Wrong key+value per-block sum.
    assert!(matches!(
        store.write_contiguous_kv_blocks_sync(ContiguousKvBlockBatch {
            layer_index: 0,
            first_block_id: 0,
            block_count: 1,
            keys_bytes: &[0_u8; 4_000],
            key_block_bytes: 4_000,
            values_bytes: &[0_u8; 4_000],
            value_block_bytes: 4_000,
        }),
        Err(PagedKvStoreError::BlockPayloadSizeMismatch {
            actual_bytes: 8_000,
            expected_bytes: 8_192,
        })
    ));

    // Truncated keys_bytes slice.
    assert!(matches!(
        store.write_contiguous_kv_blocks_sync(ContiguousKvBlockBatch {
            layer_index: 0,
            first_block_id: 0,
            block_count: 2,
            keys_bytes: &[0_u8; 4_096],
            key_block_bytes: 4_096,
            values_bytes: &[0_u8; 8_192],
            value_block_bytes: 4_096,
        }),
        Err(PagedKvStoreError::BlockPayloadSizeMismatch {
            actual_bytes: 4_096,
            expected_bytes: 8_192,
        })
    ));

    // Overflowing u32 block_id range.
    assert!(matches!(
        store.write_contiguous_kv_blocks_sync(ContiguousKvBlockBatch {
            layer_index: 0,
            first_block_id: u32::MAX,
            block_count: 2,
            keys_bytes: &[0_u8; 8_192],
            key_block_bytes: 4_096,
            values_bytes: &[0_u8; 8_192],
            value_block_bytes: 4_096,
        }),
        Err(PagedKvStoreError::InvalidHeader { .. })
    ));
    assert_eq!(store.stored_block_count(), 0);

    drop(store);
    let _ = std::fs::remove_file(&path);
}
