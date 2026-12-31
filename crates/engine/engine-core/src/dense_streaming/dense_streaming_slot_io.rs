//! Unix parallel slab fill helpers for [`super::dense_streaming_slots`].
//!
//! Uses sampled `mincore` residency checks to pick between parallel userspace
//! `memcpy` from `macos_file_cache` (~104 GB/s) and parallel `preadv` for cold
//! storage reads, with zero Metal page-table mapping and zero MLX CPU
//! primitives.

use std::fs::File;
use std::os::fd::AsFd;

use super::dense_streaming_slots::DenseLayerSlabLayout;
use super::error::DenseStreamingError;

/// Upper bound on one parallel copy/read chunk inside a large tensor so all
/// helper threads stay balanced even when a single weight matrix is 30–40 MiB.
const MAX_PARALLEL_RECORD_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Maximum evenly-spaced page residency probes (`mincore`) per layer before
/// deciding between direct userspace parallel `memcpy` from `macos_file_cache`
/// and parallel `preadv` for cold storage reads. Eight probes cost ~5 us total
/// and avoid per-chunk kernel `vm_map` lock contention.
const LAYER_RESIDENCY_SAMPLE_COUNT: usize = 8;

fn mapped_shard_at(
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    shard_position: usize,
) -> Option<&expert_record_reader::MappedReadOnlyFile> {
    mapped_shards.get(shard_position).and_then(Option::as_ref)
}

pub(super) fn layer_is_resident_in_macos_file_cache(
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    layout: &DenseLayerSlabLayout,
) -> bool {
    if layout.tensors.is_empty() {
        return false;
    }
    for tensor in &layout.tensors {
        let Some(mapped) = mapped_shard_at(mapped_shards, tensor.shard_position) else {
            return false;
        };
        if mapped
            .slice_at(tensor.file_start_offset, tensor.byte_count)
            .is_none()
        {
            return false;
        }
    }
    let sample_step = (layout.tensors.len() / LAYER_RESIDENCY_SAMPLE_COUNT).max(1);
    for tensor in layout.tensors.iter().step_by(sample_step) {
        let Some(mapped) = mapped_shard_at(mapped_shards, tensor.shard_position) else {
            return false;
        };
        if !mapped.is_page_resident(tensor.file_start_offset) {
            return false;
        }
        if tensor.byte_count > 1 {
            let last_byte_offset = tensor.file_start_offset + (tensor.byte_count as u64 - 1);
            if !mapped.is_page_resident(last_byte_offset) {
                return false;
            }
        }
    }
    true
}

fn split_slab_tensor_slices<'slab>(
    layout: &DenseLayerSlabLayout,
    slab_bytes: &'slab mut [u8],
) -> Result<Vec<(&'slab mut [u8], usize)>, DenseStreamingError> {
    let mut remaining_slab = slab_bytes.get_mut(..layout.aligned_byte_count).ok_or(
        DenseStreamingError::InvalidInput {
            description: "dense streaming slab is smaller than the layer layout",
        },
    )?;
    let mut current_offset = 0_usize;
    let mut tensor_slices = Vec::with_capacity(layout.tensors.len());
    for (tensor_index, tensor) in layout.tensors.iter().enumerate() {
        let padding_bytes = tensor.slab_byte_offset.saturating_sub(current_offset);
        let (_, after_padding) = remaining_slab.split_at_mut(padding_bytes);
        let (tensor_slice, tail_slab) = after_padding.split_at_mut(tensor.byte_count);
        remaining_slab = tail_slab;
        current_offset = tensor.slab_byte_offset + tensor.byte_count;
        if !tensor_slice.is_empty() {
            tensor_slices.push((tensor_slice, tensor_index));
        }
    }
    Ok(tensor_slices)
}

pub(super) fn copy_layout_from_mapped_shards_unix(
    reader: &expert_record_reader::ExpertRecordReader,
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    layout: &DenseLayerSlabLayout,
    slab_bytes: &mut [u8],
) -> Result<(), DenseStreamingError> {
    let mut memory_copies = Vec::with_capacity(layout.tensors.len() * 2);
    for (tensor_slice, tensor_index) in split_slab_tensor_slices(layout, slab_bytes)? {
        let tensor = &layout.tensors[tensor_index];
        let mapped_shard = mapped_shard_at(mapped_shards, tensor.shard_position).ok_or(
            DenseStreamingError::InvalidInput {
                description: "a dense layer copy names a shard without a read-only mapping",
            },
        )?;
        let source_slice = mapped_shard
            .slice_at(tensor.file_start_offset, tensor.byte_count)
            .ok_or(DenseStreamingError::InvalidInput {
                description: "a dense layer tensor extends past its mapped shard",
            })?;
        for (source_chunk, destination_chunk) in source_slice
            .chunks(MAX_PARALLEL_RECORD_CHUNK_BYTES)
            .zip(tensor_slice.chunks_mut(MAX_PARALLEL_RECORD_CHUNK_BYTES))
        {
            memory_copies.push(expert_record_reader::MemoryCopy {
                source: source_chunk,
                destination: destination_chunk,
            });
        }
    }
    reader
        .copy_parallel(&mut memory_copies)
        .map_err(|copy_error| DenseStreamingError::WeightSourceDescriptor {
            description: "failed to copy resident dense layer into pre-mapped slab",
            source: std::io::Error::other(copy_error.to_string()),
        })
}

pub(super) fn read_layout_into_slab_unix(
    reader: &expert_record_reader::ExpertRecordReader,
    shard_files: &[Option<File>],
    mapped_shards: &[Option<expert_record_reader::MappedReadOnlyFile>],
    layout: &DenseLayerSlabLayout,
    slab_bytes: &mut [u8],
) -> Result<(), DenseStreamingError> {
    if layer_is_resident_in_macos_file_cache(mapped_shards, layout) {
        return copy_layout_from_mapped_shards_unix(reader, mapped_shards, layout, slab_bytes);
    }
    let mut record_reads = Vec::with_capacity(layout.tensors.len() * 2);
    for (tensor_slice, tensor_index) in split_slab_tensor_slices(layout, slab_bytes)? {
        let tensor = &layout.tensors[tensor_index];
        let shard_file =
            super::dense_streaming_slots::require_shard_file(shard_files, tensor.shard_position)?;
        let mut chunk_file_offset = tensor.file_start_offset;
        for chunk in tensor_slice.chunks_mut(MAX_PARALLEL_RECORD_CHUNK_BYTES) {
            let chunk_len = chunk.len() as u64;
            record_reads.push(expert_record_reader::RecordRead {
                file: shard_file.as_fd(),
                file_offset: chunk_file_offset,
                destinations: vec![chunk],
            });
            chunk_file_offset = chunk_file_offset.saturating_add(chunk_len);
        }
    }
    reader.read(&mut record_reads).map_err(|read_error| {
        DenseStreamingError::WeightSourceDescriptor {
            description: "failed to read streamed dense layer into pre-mapped slab",
            source: std::io::Error::other(read_error.to_string()),
        }
    })
}
