use std::io::Write;
use std::os::fd::AsFd;
use std::time::{Duration, Instant};

use super::{
    ExpertRecordReader, RECORD_TRUNCATED_STATUS, RecordRead, RecordReadError,
    open_for_direct_reads, read_result,
};

const BLOCK_BYTES: usize = 4096;

/// A file whose every byte names its 4 KiB block, so a misplaced read shows
/// up as the wrong block number.
fn numbered_block_file(block_count: usize) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().expect("a scratch file");
    for block_index in 0..block_count {
        file.write_all(&vec![block_index as u8; BLOCK_BYTES])
            .expect("the block writes");
    }
    file.flush().expect("the file flushes");
    file
}

/// One batch of one block, which is what starts the awake reads.
fn read_one_block(reader: &ExpertRecordReader, file: &tempfile::NamedTempFile) {
    let mut destination = vec![0xFF_u8; BLOCK_BYTES];
    let mut record_reads = vec![RecordRead {
        file: file.as_file().as_fd(),
        file_offset: 0,
        destinations: vec![destination.as_mut_slice()],
    }];
    reader.read(&mut record_reads).expect("the batch reads");
}

#[test]
fn should_read_reverse_scattered_oversubscribed_and_direct_batches_plus_empty_boundaries() {
    let file = numbered_block_file(64);
    let reader = ExpertRecordReader::new(2).expect("the reader starts");
    assert_eq!(reader.read(&mut []), Ok(()));
    assert_eq!(
        reader.read(&mut [RecordRead {
            file: file.as_file().as_fd(),
            file_offset: 0,
            destinations: Vec::new(),
        }]),
        Ok(())
    );

    // Reverse file order catches any read that ignores its per-record offset,
    // and 64 records on 2 threads exercises work stealing across the queue.
    let mut destinations = vec![vec![0xFF_u8; BLOCK_BYTES]; 64];
    let mut reverse_reads: Vec<RecordRead<'_>> = destinations
        .iter_mut()
        .enumerate()
        .map(|(slot_index, destination)| RecordRead {
            file: file.as_file().as_fd(),
            file_offset: ((63 - slot_index) * BLOCK_BYTES) as u64,
            destinations: vec![destination.as_mut_slice()],
        })
        .collect();
    reader
        .read(&mut reverse_reads)
        .expect("reverse batch reads");
    drop(reverse_reads);
    for (slot_index, destination) in destinations.iter().enumerate() {
        assert!(
            destination
                .iter()
                .all(|&byte| byte == (63 - slot_index) as u8)
        );
    }

    let inline_reader = ExpertRecordReader::new(0).expect("zero-worker reader starts");
    let mut first_part = vec![0xFF_u8; BLOCK_BYTES];
    let mut second_part = vec![0xFF_u8; 2 * BLOCK_BYTES];
    inline_reader
        .read(&mut [RecordRead {
            file: file.as_file().as_fd(),
            file_offset: BLOCK_BYTES as u64,
            destinations: vec![first_part.as_mut_slice(), second_part.as_mut_slice()],
        }])
        .expect("scattered record reads");
    assert!(first_part.iter().all(|&byte| byte == 1));
    assert!(second_part[..BLOCK_BYTES].iter().all(|&byte| byte == 2));
    assert!(second_part[BLOCK_BYTES..].iter().all(|&byte| byte == 3));

    let direct_file = open_for_direct_reads(file.path()).expect("opens for direct reads");
    let mut direct_destination = vec![0xFF_u8; BLOCK_BYTES];
    reader
        .read(&mut [RecordRead {
            file: direct_file.as_fd(),
            file_offset: (5 * BLOCK_BYTES) as u64,
            destinations: vec![direct_destination.as_mut_slice()],
        }])
        .expect("direct descriptor reads");
    assert!(direct_destination.iter().all(|&byte| byte == 5));
}

#[test]
fn should_serve_back_to_back_and_concurrent_caller_batches_without_cross_batch_races() {
    // Late-waking workers from an earlier batch must never consume a slot from the next batch.
    let file = numbered_block_file(16);
    let sequential_reader = ExpertRecordReader::new(6).expect("the reader starts");
    for _ in 0..500 {
        let mut destinations = vec![vec![0xFF_u8; BLOCK_BYTES]; 4];
        let mut record_reads: Vec<RecordRead<'_>> = destinations
            .iter_mut()
            .enumerate()
            .map(|(block_index, destination)| RecordRead {
                file: file.as_file().as_fd(),
                file_offset: (block_index * BLOCK_BYTES) as u64,
                destinations: vec![destination.as_mut_slice()],
            })
            .collect();
        sequential_reader
            .read(&mut record_reads)
            .expect("batch reads");
        drop(record_reads);
        for (block_index, destination) in destinations.iter().enumerate() {
            assert_eq!(destination[0], block_index as u8);
            assert_eq!(destination[BLOCK_BYTES - 1], block_index as u8);
        }
    }

    let shared_reader = ExpertRecordReader::new(4).expect("the reader starts");
    std::thread::scope(|scope| {
        for caller_index in 0..4_usize {
            let reader_ref = &shared_reader;
            let file_ref = &file;
            scope.spawn(move || {
                for _ in 0..100 {
                    let mut destination = vec![0xFF_u8; BLOCK_BYTES];
                    reader_ref
                        .read(&mut [RecordRead {
                            file: file_ref.as_file().as_fd(),
                            file_offset: (caller_index * BLOCK_BYTES) as u64,
                            destinations: vec![destination.as_mut_slice()],
                        }])
                        .expect("concurrent batch reads");
                    assert!(destination.iter().all(|&byte| byte == caller_index as u8));
                }
            });
        }
    });
}

#[test]
fn should_map_native_statuses_and_reject_missing_files() {
    assert_eq!(read_result(0), Ok(()));
    assert_eq!(
        read_result(RECORD_TRUNCATED_STATUS),
        Err(RecordReadError::RecordTruncated)
    );
    assert_eq!(
        read_result(libc::EIO),
        Err(RecordReadError::ReadFailed {
            errno: libc::EIO,
            description: std::io::Error::from_raw_os_error(libc::EIO).to_string(),
        })
    );
    assert!(matches!(
        read_result(i32::MIN),
        Err(RecordReadError::ReadFailed {
            errno: i32::MIN,
            ..
        })
    ));
    assert!(open_for_direct_reads(std::path::Path::new("/nonexistent/astro/experts")).is_err());
}

#[test]
fn should_reject_truncated_unreadable_or_out_of_range_record_batches() {
    let file = numbered_block_file(2);
    let reader = ExpertRecordReader::new(2).expect("the reader starts");
    let mut two_blocks = vec![0_u8; 2 * BLOCK_BYTES];
    assert_eq!(
        reader.read(&mut [RecordRead {
            file: file.as_file().as_fd(),
            file_offset: BLOCK_BYTES as u64,
            destinations: vec![two_blocks.as_mut_slice()],
        }]),
        Err(RecordReadError::RecordTruncated)
    );

    let mut one_block = vec![0_u8; BLOCK_BYTES];
    assert_eq!(
        reader.read(&mut [RecordRead {
            file: file.as_file().as_fd(),
            file_offset: u64::MAX,
            destinations: vec![one_block.as_mut_slice()],
        }]),
        Err(RecordReadError::ReadOutOfRange {
            file_offset: u64::MAX,
            destination_count: 1,
        })
    );

    let write_only = std::fs::OpenOptions::new()
        .write(true)
        .open(file.path())
        .expect("opens write-only");
    let mut valid_destination = vec![0_u8; BLOCK_BYTES];
    let mut refused_destination = vec![0_u8; BLOCK_BYTES];
    let batch_error = reader
        .read(&mut [
            RecordRead {
                file: file.as_file().as_fd(),
                file_offset: 0,
                destinations: vec![valid_destination.as_mut_slice()],
            },
            RecordRead {
                file: write_only.as_fd(),
                file_offset: 0,
                destinations: vec![refused_destination.as_mut_slice()],
            },
        ])
        .expect_err("write-only descriptor fails batch");
    assert!(
        matches!(batch_error, RecordReadError::ReadFailed { errno, .. } if errno == libc::EBADF)
    );
}

#[test]
fn should_keep_storage_awake_across_files_without_blocking_batches_and_stop_after_linger() {
    let first_file = numbered_block_file(8);
    let second_file = numbered_block_file(8);

    let idle_reader = ExpertRecordReader::new(1).expect("the reader starts");
    read_one_block(&idle_reader, &first_file);
    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(idle_reader.awake_read_count(), 0);

    // Zero pause makes the awake thread read back-to-back; it must not hold a lock that blocks batches.
    let active_reader = ExpertRecordReader::new(2).expect("the reader starts");
    active_reader.keep_storage_awake(Duration::ZERO, Duration::from_millis(20));
    let started_at = Instant::now();
    for batch_index in 0..200_usize {
        let chosen_file = if batch_index % 2 == 0 {
            &first_file
        } else {
            &second_file
        };
        let block_index = batch_index % 8;
        let mut destination = vec![0xFF_u8; BLOCK_BYTES];
        active_reader
            .read(&mut [RecordRead {
                file: chosen_file.as_file().as_fd(),
                file_offset: (block_index * BLOCK_BYTES) as u64,
                destinations: vec![destination.as_mut_slice()],
            }])
            .expect("batch reads while storage stays awake");
        assert!(destination.iter().all(|&byte| byte == block_index as u8));
    }
    assert!(started_at.elapsed() < Duration::from_secs(2));
    active_reader.keep_storage_awake(Duration::from_micros(100), Duration::ZERO);
    read_one_block(&active_reader, &first_file);

    let linger_reader = ExpertRecordReader::new(0).expect("the reader starts");
    linger_reader.keep_storage_awake(Duration::from_micros(200), Duration::from_millis(10));
    assert_eq!(linger_reader.awake_read_count(), 0);
    read_one_block(&linger_reader, &first_file);
    std::thread::sleep(Duration::from_millis(50));
    let settled_awake_reads = linger_reader.awake_read_count();
    assert!(settled_awake_reads > 0);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(linger_reader.awake_read_count(), settled_awake_reads);
}

#[test]
fn should_map_read_only_files_copy_slices_in_parallel_and_reject_empty_or_mismatched_copies() {
    let empty_file = tempfile::NamedTempFile::new().expect("empty file");
    assert!(
        crate::MappedReadOnlyFile::map(empty_file.as_file())
            .expect("empty map succeeds")
            .is_none()
    );

    let file = numbered_block_file(8);
    let mapped = crate::MappedReadOnlyFile::map(file.as_file())
        .expect("file should map")
        .expect("non-empty file produces a mapping");
    assert_eq!(mapped.byte_length(), 8 * BLOCK_BYTES);
    assert!(mapped.slice_at((8 * BLOCK_BYTES) as u64, 1).is_none());
    assert!(!mapped.is_page_resident((8 * BLOCK_BYTES) as u64));

    let reader = ExpertRecordReader::new(3).expect("the reader starts");
    let mut destinations = vec![vec![0xFF_u8; BLOCK_BYTES]; 4];
    let mut copies: Vec<crate::MemoryCopy<'_>> = destinations
        .iter_mut()
        .enumerate()
        .map(|(slot_index, destination)| crate::MemoryCopy {
            source: mapped
                .slice_at(((7 - slot_index) * BLOCK_BYTES) as u64, BLOCK_BYTES)
                .expect("mapped slice in range"),
            destination: destination.as_mut_slice(),
        })
        .collect();
    reader.copy_parallel(&mut copies).expect("parallel copy");
    drop(copies);
    for (slot_index, destination) in destinations.iter().enumerate() {
        assert!(
            destination
                .iter()
                .all(|&byte| byte == (7 - slot_index) as u8)
        );
    }
    // Touching the mapped file brought its pages into `macos_file_cache`.
    assert!(mapped.is_page_resident(0));

    let mut short_destination = vec![0_u8; BLOCK_BYTES - 1];
    assert_eq!(
        reader.copy_parallel(&mut [crate::MemoryCopy {
            source: mapped.slice_at(0, BLOCK_BYTES).expect("first block"),
            destination: short_destination.as_mut_slice(),
        }]),
        Err(RecordReadError::RecordTruncated)
    );
}
