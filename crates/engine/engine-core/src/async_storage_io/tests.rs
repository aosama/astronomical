use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use tempfile::tempdir;

use super::{
    AsyncBlockReader, PosixPreadPool, STORAGE_PAGE_ALIGNMENT_BYTES, StorageFileId, StorageIoError,
    StorageReadAlignment, StorageReadBatchPlan, StorageReadRequest,
};

fn create_test_files(
    file_count: usize,
    file_size_bytes: usize,
) -> (tempfile::TempDir, Arc<Vec<File>>) {
    let temp_directory = tempdir().expect("tempdir");
    let mut files = Vec::with_capacity(file_count);
    for file_index in 0..file_count {
        let file_path = temp_directory
            .path()
            .join(format!("shard_{file_index}.bin"));
        let mut payload = vec![0_u8; file_size_bytes];
        for (byte_offset, byte_slot) in payload.iter_mut().enumerate() {
            *byte_slot = ((file_index * 37 + byte_offset) & 0xFF) as u8;
        }
        let mut writer = File::create(&file_path).expect("create file");
        writer.write_all(&payload).expect("write payload");
        writer.sync_all().expect("sync file");
        files.push(File::open(&file_path).expect("open read file"));
    }
    (temp_directory, Arc::new(files))
}

#[test]
fn should_read_multi_file_disjoint_slices_bit_for_bit_with_split_issue_and_finish() {
    let (_temp_dir, files) = create_test_files(8, 16_384);
    let pool = PosixPreadPool::new(4);

    // Issue two overlapping batches back-to-back before finishing either to
    // verify true non-blocking queued dispatch.
    let mut reads_a = Vec::new();
    let mut expected_a = Vec::new();
    for file_index in 0..8_usize {
        let file_offset_bytes = (file_index * STORAGE_PAGE_ALIGNMENT_BYTES / 2) as u64;
        let byte_count = 512;
        let destination_offset_bytes = file_index * byte_count;
        reads_a.push(StorageReadRequest {
            file_id: StorageFileId(file_index),
            file_offset_bytes,
            byte_count,
            destination_offset_bytes,
        });
        for rel in 0..byte_count {
            expected_a.push(((file_index * 37 + file_offset_bytes as usize + rel) & 0xFF) as u8);
        }
    }
    // Reverse order in batch B to exercise out-of-order destination range validation.
    let mut reads_b = reads_a.clone();
    reads_b.reverse();

    let pending_a = pool
        .issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 8 * 512,
                required_alignment: StorageReadAlignment::Any,
                reads: reads_a,
            },
        )
        .expect("issue batch A");
    let pending_b = pool
        .issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 8 * 512,
                required_alignment: StorageReadAlignment::Any,
                reads: reads_b,
            },
        )
        .expect("issue batch B");

    let completed_b = pool.finish(pending_b).expect("finish batch B");
    let completed_a = pool.finish(pending_a).expect("finish batch A");
    assert_eq!(completed_a.as_slice(), expected_a.as_slice());
    assert_eq!(completed_b.as_slice(), expected_a.as_slice());
}

#[test]
fn should_handle_empty_zero_byte_inline_and_page_aligned_batches() {
    let (_temp_dir, files) = create_test_files(2, 8192);
    let pool = PosixPreadPool::new(2);

    let empty_batch = pool
        .execute(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 0,
                required_alignment: StorageReadAlignment::FixedBytes(STORAGE_PAGE_ALIGNMENT_BYTES),
                reads: Vec::new(),
            },
        )
        .expect("empty batch");
    assert!(empty_batch.is_empty());

    let aligned_batch = pool
        .execute(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: STORAGE_PAGE_ALIGNMENT_BYTES,
                required_alignment: StorageReadAlignment::FixedBytes(STORAGE_PAGE_ALIGNMENT_BYTES),
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(1),
                    file_offset_bytes: STORAGE_PAGE_ALIGNMENT_BYTES as u64,
                    byte_count: STORAGE_PAGE_ALIGNMENT_BYTES,
                    destination_offset_bytes: 0,
                }],
            },
        )
        .expect("single 4 KiB page read");
    assert_eq!(aligned_batch.len(), STORAGE_PAGE_ALIGNMENT_BYTES);
    assert_eq!(
        aligned_batch.as_slice()[0],
        ((37 + STORAGE_PAGE_ALIGNMENT_BYTES) & 0xFF) as u8
    );

    // Zero-worker inline fallback must produce identical bytes.
    let inline_pool = PosixPreadPool::new(0);
    let inline_batch = inline_pool
        .execute(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: STORAGE_PAGE_ALIGNMENT_BYTES,
                required_alignment: StorageReadAlignment::FixedBytes(STORAGE_PAGE_ALIGNMENT_BYTES),
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(1),
                    file_offset_bytes: STORAGE_PAGE_ALIGNMENT_BYTES as u64,
                    byte_count: STORAGE_PAGE_ALIGNMENT_BYTES,
                    destination_offset_bytes: 0,
                }],
            },
        )
        .expect("inline fallback read");
    assert_eq!(inline_batch.as_slice(), aligned_batch.as_slice());
}

#[test]
fn should_cancel_cleanly_when_pending_batch_is_dropped_without_finish() {
    let (_temp_dir, files) = create_test_files(4, 4096);
    let pool = PosixPreadPool::new(2);
    let pending = pool
        .issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 4 * 1024,
                required_alignment: StorageReadAlignment::Any,
                reads: (0..4)
                    .map(|file_index| StorageReadRequest {
                        file_id: StorageFileId(file_index),
                        file_offset_bytes: 0,
                        byte_count: 1024,
                        destination_offset_bytes: file_index * 1024,
                    })
                    .collect(),
            },
        )
        .expect("issue batch");
    drop(pending);

    // Subsequent batches on the same pool must still succeed cleanly.
    let follow_up = pool
        .execute(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 16,
                required_alignment: StorageReadAlignment::Any,
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(0),
                    file_offset_bytes: 0,
                    byte_count: 16,
                    destination_offset_bytes: 0,
                }],
            },
        )
        .expect("follow-up read after drop");
    assert_eq!(follow_up.as_slice()[5], 5);
}

#[test]
fn should_reject_invalid_file_and_unaligned_reads() {
    let (_temp_dir, files) = create_test_files(2, 4096);
    let pool = PosixPreadPool::new(2);

    assert!(matches!(
        pool.issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 16,
                required_alignment: StorageReadAlignment::Any,
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(9),
                    file_offset_bytes: 0,
                    byte_count: 16,
                    destination_offset_bytes: 0,
                }],
            },
        ),
        Err(StorageIoError::InvalidFileId {
            file_id: 9,
            file_count: 2
        })
    ));

    assert!(matches!(
        pool.issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 4096,
                required_alignment: StorageReadAlignment::FixedBytes(0),
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(0),
                    file_offset_bytes: 0,
                    byte_count: 4096,
                    destination_offset_bytes: 0,
                }],
            },
        ),
        Err(StorageIoError::InvalidAlignment { alignment_bytes: 0 })
    ));

    assert!(matches!(
        pool.issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 4096,
                required_alignment: StorageReadAlignment::FixedBytes(STORAGE_PAGE_ALIGNMENT_BYTES),
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(0),
                    file_offset_bytes: 128,
                    byte_count: 4096,
                    destination_offset_bytes: 0,
                }],
            },
        ),
        Err(StorageIoError::UnalignedFileOffset { .. })
    ));

    assert!(matches!(
        pool.issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 4096,
                required_alignment: StorageReadAlignment::FixedBytes(STORAGE_PAGE_ALIGNMENT_BYTES),
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(0),
                    file_offset_bytes: 0,
                    byte_count: 1024,
                    destination_offset_bytes: 0,
                }],
            },
        ),
        Err(StorageIoError::UnalignedByteCount { .. })
    ));
}

#[test]
fn should_reject_out_of_bounds_overlapping_and_short_reads() {
    let (_temp_dir, files) = create_test_files(2, 4096);
    let pool = PosixPreadPool::new(2);

    assert!(matches!(
        pool.issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 64,
                required_alignment: StorageReadAlignment::Any,
                reads: vec![
                    StorageReadRequest {
                        file_id: StorageFileId(0),
                        file_offset_bytes: 0,
                        byte_count: 40,
                        destination_offset_bytes: 0,
                    },
                    StorageReadRequest {
                        file_id: StorageFileId(1),
                        file_offset_bytes: 0,
                        byte_count: 32,
                        destination_offset_bytes: 32,
                    },
                ],
            },
        ),
        Err(StorageIoError::OverlappingDestinationRanges { .. })
    ));

    assert!(matches!(
        pool.issue(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 32,
                required_alignment: StorageReadAlignment::Any,
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(0),
                    file_offset_bytes: 0,
                    byte_count: 64,
                    destination_offset_bytes: 0,
                }],
            },
        ),
        Err(StorageIoError::DestinationOutOfBounds { .. })
    ));

    // Short read past EOF must fail closed on finish.
    assert!(matches!(
        pool.execute(
            &files,
            StorageReadBatchPlan {
                total_destination_bytes: 128,
                required_alignment: StorageReadAlignment::Any,
                reads: vec![StorageReadRequest {
                    file_id: StorageFileId(0),
                    file_offset_bytes: 4050,
                    byte_count: 128,
                    destination_offset_bytes: 0,
                }],
            },
        ),
        Err(StorageIoError::ReadFailed { .. })
    ));
}
