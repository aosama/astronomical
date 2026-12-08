//! Value types and upfront plan validation for `async_storage_io`.

use super::error::StorageIoError;

/// Standard NVMe / macOS APFS page alignment in bytes (4 KiB).
pub const STORAGE_PAGE_ALIGNMENT_BYTES: usize = 4096;

/// Handle indexing into a caller-owned `Arc<Vec<File>>` descriptor table.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct StorageFileId(pub usize);

/// Alignment policy enforced on every read's file offset and byte length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageReadAlignment {
    /// Byte-granular reads (used by sub-page n-gram table rows).
    Any,
    /// Every read's `file_offset_bytes` and `byte_count` must be multiples of
    /// the given alignment in bytes (for example `STORAGE_PAGE_ALIGNMENT_BYTES`).
    FixedBytes(usize),
}

/// One positional byte range read landing directly at `destination_offset_bytes`
/// inside a batch's contiguous output buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StorageReadRequest {
    pub file_id: StorageFileId,
    pub file_offset_bytes: u64,
    pub byte_count: usize,
    pub destination_offset_bytes: usize,
}

/// Validated batch of positional reads writing into disjoint slices of one
/// contiguous staging buffer of `total_destination_bytes`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StorageReadBatchPlan {
    pub total_destination_bytes: usize,
    pub required_alignment: StorageReadAlignment,
    pub reads: Vec<StorageReadRequest>,
}

impl StorageReadBatchPlan {
    /// Validates file bounds, optional byte alignment, destination bounds, and
    /// pairwise disjointness of destination slices before any worker touches
    /// the staging buffer.
    pub fn validate(&self, file_count: usize) -> Result<(), StorageIoError> {
        let required_alignment = match self.required_alignment {
            StorageReadAlignment::Any => None,
            StorageReadAlignment::FixedBytes(0) => {
                return Err(StorageIoError::InvalidAlignment { alignment_bytes: 0 });
            }
            StorageReadAlignment::FixedBytes(alignment_bytes) => Some(alignment_bytes),
        };
        let mut ranges_are_sorted_and_disjoint = true;
        let mut previous_end_bytes = 0_usize;
        for (read_index, read_request) in self.reads.iter().enumerate() {
            let range_end_bytes = self.validate_single_read(
                read_index,
                read_request,
                file_count,
                required_alignment,
            )?;
            if read_request.byte_count > 0 {
                if read_request.destination_offset_bytes < previous_end_bytes {
                    ranges_are_sorted_and_disjoint = false;
                }
                previous_end_bytes = range_end_bytes;
            }
        }
        if !ranges_are_sorted_and_disjoint {
            verify_unsorted_destination_ranges_disjoint(&self.reads)?;
        }
        Ok(())
    }

    fn validate_single_read(
        &self,
        read_index: usize,
        read_request: &StorageReadRequest,
        file_count: usize,
        required_alignment: Option<usize>,
    ) -> Result<usize, StorageIoError> {
        if read_request.file_id.0 >= file_count {
            return Err(StorageIoError::InvalidFileId {
                file_id: read_request.file_id.0,
                file_count,
            });
        }
        if let Some(alignment_bytes) = required_alignment {
            let alignment_u64 = alignment_bytes as u64;
            if !read_request.file_offset_bytes.is_multiple_of(alignment_u64) {
                return Err(StorageIoError::UnalignedFileOffset {
                    read_index,
                    file_offset_bytes: read_request.file_offset_bytes,
                    required_alignment_bytes: alignment_bytes,
                });
            }
            if !read_request.byte_count.is_multiple_of(alignment_bytes) {
                return Err(StorageIoError::UnalignedByteCount {
                    read_index,
                    byte_count: read_request.byte_count,
                    required_alignment_bytes: alignment_bytes,
                });
            }
        }
        let range_end_bytes = read_request
            .destination_offset_bytes
            .checked_add(read_request.byte_count)
            .ok_or(StorageIoError::DestinationRangeOverflow {
                read_index,
                destination_offset_bytes: read_request.destination_offset_bytes,
                byte_count: read_request.byte_count,
            })?;
        if range_end_bytes > self.total_destination_bytes {
            return Err(StorageIoError::DestinationOutOfBounds {
                read_index,
                range_end_bytes,
                total_destination_bytes: self.total_destination_bytes,
            });
        }
        Ok(range_end_bytes)
    }
}

fn verify_unsorted_destination_ranges_disjoint(
    reads: &[StorageReadRequest],
) -> Result<(), StorageIoError> {
    let mut non_empty_ranges: Vec<(usize, usize)> = Vec::with_capacity(reads.len());
    for read_request in reads {
        if read_request.byte_count > 0 {
            non_empty_ranges.push((
                read_request.destination_offset_bytes,
                read_request.destination_offset_bytes + read_request.byte_count,
            ));
        }
    }
    non_empty_ranges.sort_unstable_by_key(|&(start_bytes, _)| start_bytes);
    for pair in non_empty_ranges.windows(2) {
        let first_range_end_bytes = pair[0].1;
        let second_range_start_bytes = pair[1].0;
        if second_range_start_bytes < first_range_end_bytes {
            return Err(StorageIoError::OverlappingDestinationRanges {
                first_range_end_bytes,
                second_range_start_bytes,
            });
        }
    }
    Ok(())
}

/// Completed contiguous staging buffer filled by an `AsyncBlockReader` batch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedStorageBatch {
    bytes: Vec<u8>,
}

impl CompletedStorageBatch {
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}
