//! Typed errors for `async_storage_io` batch planning and execution.

use thiserror::Error;

/// Failure returned when validating or executing an asynchronous storage batch.
#[derive(Debug, Error)]
pub enum StorageIoError {
    #[error(
        "storage read addressed file_id {file_id} outside registered table of {file_count} files"
    )]
    InvalidFileId { file_id: usize, file_count: usize },

    #[error("storage alignment requirement must be non-zero, got {alignment_bytes}")]
    InvalidAlignment { alignment_bytes: usize },

    #[error(
        "storage read {read_index} file offset {file_offset_bytes} is not aligned to {required_alignment_bytes} bytes"
    )]
    UnalignedFileOffset {
        read_index: usize,
        file_offset_bytes: u64,
        required_alignment_bytes: usize,
    },

    #[error(
        "storage read {read_index} byte count {byte_count} is not aligned to {required_alignment_bytes} bytes"
    )]
    UnalignedByteCount {
        read_index: usize,
        byte_count: usize,
        required_alignment_bytes: usize,
    },

    #[error(
        "storage read {read_index} destination range {destination_offset_bytes} + {byte_count} overflowed usize"
    )]
    DestinationRangeOverflow {
        read_index: usize,
        destination_offset_bytes: usize,
        byte_count: usize,
    },

    #[error(
        "storage read {read_index} destination end {range_end_bytes} exceeds batch buffer size {total_destination_bytes}"
    )]
    DestinationOutOfBounds {
        read_index: usize,
        range_end_bytes: usize,
        total_destination_bytes: usize,
    },

    #[error(
        "storage read destination ranges overlap: prior range ended at {first_range_end_bytes} while next starts at {second_range_start_bytes}"
    )]
    OverlappingDestinationRanges {
        first_range_end_bytes: usize,
        second_range_start_bytes: usize,
    },

    #[error(
        "storage read failed on file_id {file_id} at offset {file_offset_bytes} ({byte_count} bytes): {source}"
    )]
    ReadFailed {
        file_id: usize,
        file_offset_bytes: u64,
        byte_count: usize,
        #[source]
        source: std::io::Error,
    },

    #[error("storage batch finished with {remaining_reads} incomplete reads")]
    IncompleteBatch { remaining_reads: usize },
}
