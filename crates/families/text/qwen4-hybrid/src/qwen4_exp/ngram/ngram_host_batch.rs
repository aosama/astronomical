//! Host-side n-gram batch planning, deterministic read shuffling, memo hit/miss
//! partitioning, and byte-to-u32 packing for `NgramTable` (#3175).

use std::collections::HashMap;
use std::fs::File;

use engine_core::async_storage_io::{
    PendingStorageBatch, StorageFileId, StorageIoError, StorageReadAlignment, StorageReadBatchPlan,
    StorageReadRequest, open_independent_direct_read_file_bypassing_macos_file_cache,
};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::embedding_row_reads::embedding_row_intervals;

use super::ngram_row_memo::{NgramRowByteLayout, NgramRowMemo, splitmix64_next};
use super::ngram_table::{NgramShard, NgramTensorDescriptor, PreparedNgramHostBuffers};
use super::ngram_table_geometry::NgramTableGeometry;

/// Registers one `(direct_file, macos_file_cache_file)` pair per unique
/// `(dev, ino)` shard so streamed/tight-memory workloads bypass
/// `macos_file_cache` via `F_NOCACHE` while fully resident models can reuse
/// `macos_file_cache` pages without duplicating descriptors across tensors in
/// the same shard (#3175).
pub(super) fn register_isolated_shard_file_pair(
    source_file: File,
    direct_files: &mut Vec<File>,
    macos_file_cache_files: &mut Vec<File>,
    file_id_by_identity: &mut HashMap<(u64, u64), StorageFileId>,
) -> Result<StorageFileId, TextExecutionError> {
    #[cfg(unix)]
    let file_identity = {
        use std::os::unix::fs::MetadataExt;
        source_file
            .metadata()
            .ok()
            .map(|file_metadata| (file_metadata.dev(), file_metadata.ino()))
    };
    #[cfg(not(unix))]
    let file_identity: Option<(u64, u64)> = None;

    if let Some(identity_key) = file_identity
        && let Some(&existing_id) = file_id_by_identity.get(&identity_key)
    {
        return Ok(existing_id);
    }
    let direct_file = match open_independent_direct_read_file_bypassing_macos_file_cache(
        &source_file,
    ) {
        Ok(independent_file) => independent_file,
        Err(error) => {
            tracing::warn!(
                error = %error,
                "failed to open isolated F_NOCACHE descriptor for n-gram shard; falling back to cloned descriptor"
            );
            source_file.try_clone().map_err(|source| {
                TextExecutionError::WeightSourceDescriptor {
                    description: "failed to clone validated n-gram shard descriptor",
                    source,
                }
            })?
        }
    };
    let file_id = StorageFileId(direct_files.len());
    direct_files.push(direct_file);
    macos_file_cache_files.push(source_file);
    if let Some(identity_key) = file_identity {
        file_id_by_identity.insert(identity_key, file_id);
    }
    Ok(file_id)
}

/// Validates that every n-gram shard shares identical `(packed, scale, bias)`
/// row byte counts so `NgramRowMemo` slices never panic out of bounds.
pub(super) fn validated_uniform_row_layout(
    shards: &[NgramShard],
) -> Result<NgramRowByteLayout, TextExecutionError> {
    let Some(first) = shards.first() else {
        return Ok(NgramRowByteLayout {
            packed_bytes: 0,
            scale_bytes: 0,
            bias_bytes: 0,
        });
    };
    let expected = NgramRowByteLayout {
        packed_bytes: first.packed_rows.layout.row_byte_count,
        scale_bytes: first.scales.layout.row_byte_count,
        bias_bytes: first.biases.layout.row_byte_count,
    };
    for shard in &shards[1..] {
        let actual = NgramRowByteLayout {
            packed_bytes: shard.packed_rows.layout.row_byte_count,
            scale_bytes: shard.scales.layout.row_byte_count,
            bias_bytes: shard.biases.layout.row_byte_count,
        };
        if actual != expected {
            return Err(TextExecutionError::InvalidTensor {
                tensor_name: "ple.ple_embedding.ngram_embedding".to_owned(),
                description: "n-gram shards disagree on row byte layout",
            });
        }
    }
    Ok(expected)
}

pub(super) fn prepared_buffers_from_slices(
    token_count: i32,
    requested_row_count: usize,
    total_distinct_rows: usize,
    gathered_index_by_row: Vec<i32>,
    packed_bytes: &[u8],
    scale_bytes: &[u8],
    bias_bytes: &[u8],
) -> PreparedNgramHostBuffers {
    PreparedNgramHostBuffers {
        token_count,
        requested_row_count,
        total_distinct_rows,
        gathered_index_by_row,
        packed_byte_count: packed_bytes.len(),
        packed_words: bytes_to_u32_words(packed_bytes),
        scale_byte_count: scale_bytes.len(),
        scale_words: bytes_to_u32_words(scale_bytes),
        bias_byte_count: bias_bytes.len(),
        bias_words: bytes_to_u32_words(bias_bytes),
    }
}

const SHUFFLE_SEED: u64 = 0x517c_c1b7_2722_0a95;

pub(super) struct TouchedShardPlan<'rows> {
    pub(super) shard_index: usize,
    pub(super) shard_requests: &'rows [(usize, i32)],
    pub(super) distinct_row_ids: Vec<usize>,
    pub(super) selected_row_index_by_token: Vec<i32>,
}

/// Maximum inter-row byte gap merged into one `pread` for narrow metadata
/// tensors (`scales` and `biases`, `<= 32` bytes/row). NVMe reads minimum
/// 4–16 KiB flash pages anyway, so merging narrow rows within one 16 KiB
/// window cuts cold `F_NOCACHE` IOPS ~12% with zero extra flash reads.
const NARROW_TENSOR_MAX_ROW_BYTES: usize = 32;
const NARROW_TENSOR_COALESCE_GAP_BYTES: usize = 16_384;
const NARROW_TENSOR_MAX_MERGED_READ_BYTES: usize = 65_536;

/// One contiguous slice inside the raw read staging buffer to extract when
/// gap coalescing merged nearby narrow rows into a wider `pread`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StagingSliceSpan {
    pub(super) staging_offset_bytes: usize,
    pub(super) byte_count: usize,
}

/// In-flight n-gram host read issued before Layer 0 and finished right before
/// Layer 1 consumes the embeddings.
#[derive(Debug)]
pub struct PendingNgramHostRead {
    pub(crate) token_count: i32,
    pub(super) requested_row_count: usize,
    pub(super) hit_distinct_count: usize,
    pub(super) total_distinct_rows: usize,
    pub(super) gathered_index_by_row: Vec<i32>,
    pub(super) hit_packed_bytes: Vec<u8>,
    pub(super) hit_scale_bytes: Vec<u8>,
    pub(super) hit_bias_bytes: Vec<u8>,
    pub(super) miss_packed_byte_count: usize,
    pub(super) miss_scale_byte_count: usize,
    pub(super) miss_bias_byte_count: usize,
    pub(super) miss_bias_staging_offset: usize,
    pub(super) scale_extract_spans: Option<Vec<StagingSliceSpan>>,
    pub(super) bias_extract_spans: Option<Vec<StagingSliceSpan>>,
    pub(super) miss_global_row_ids: Vec<u64>,
    pub(super) row_layout: NgramRowByteLayout,
    pub(super) pending_batch: Option<PendingStorageBatch>,
}

impl PendingNgramHostRead {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_partitioned(
        token_count: i32,
        requested_row_count: usize,
        miss_distinct_rows: usize,
        partitioned: PartitionedMemoLookup,
        miss_byte_counts: (usize, usize, usize),
        miss_bias_staging_offset: usize,
        extract_spans: (Option<Vec<StagingSliceSpan>>, Option<Vec<StagingSliceSpan>>),
        miss_global_row_ids: Vec<u64>,
        row_layout: NgramRowByteLayout,
        pending_batch: Option<PendingStorageBatch>,
    ) -> Self {
        Self {
            token_count,
            requested_row_count,
            hit_distinct_count: partitioned.hit_distinct_count,
            total_distinct_rows: partitioned.hit_distinct_count + miss_distinct_rows,
            gathered_index_by_row: partitioned.gathered_index_by_row,
            hit_packed_bytes: partitioned.hit_packed_bytes,
            hit_scale_bytes: partitioned.hit_scale_bytes,
            hit_bias_bytes: partitioned.hit_bias_bytes,
            miss_packed_byte_count: miss_byte_counts.0,
            miss_scale_byte_count: miss_byte_counts.1,
            miss_bias_byte_count: miss_byte_counts.2,
            miss_bias_staging_offset,
            scale_extract_spans: extract_spans.0,
            bias_extract_spans: extract_spans.1,
            miss_global_row_ids,
            row_layout,
            pending_batch,
        }
    }

    pub(super) fn into_prepared_buffers(
        self,
        override_slices: Option<(&[u8], &[u8], &[u8])>,
    ) -> PreparedNgramHostBuffers {
        let (packed, scales, biases) = override_slices.unwrap_or((
            &self.hit_packed_bytes,
            &self.hit_scale_bytes,
            &self.hit_bias_bytes,
        ));
        prepared_buffers_from_slices(
            self.token_count,
            self.requested_row_count,
            self.total_distinct_rows,
            self.gathered_index_by_row,
            packed,
            scales,
            biases,
        )
    }
}

pub(super) struct PlannedNgramStorageBatch {
    pub(super) batch_plan: StorageReadBatchPlan,
    pub(super) gathered_index_by_row: Vec<i32>,
    pub(super) total_distinct_rows: usize,
    pub(super) packed_byte_count: usize,
    pub(super) scale_byte_count: usize,
    pub(super) bias_byte_count: usize,
    pub(super) bias_staging_offset_bytes: usize,
    pub(super) scale_extract_spans: Option<Vec<StagingSliceSpan>>,
    pub(super) bias_extract_spans: Option<Vec<StagingSliceSpan>>,
}

pub(super) struct PartitionedMemoLookup {
    pub(super) gathered_index_by_row: Vec<i32>,
    pub(super) hit_distinct_count: usize,
    pub(super) hit_packed_bytes: Vec<u8>,
    pub(super) hit_scale_bytes: Vec<u8>,
    pub(super) hit_bias_bytes: Vec<u8>,
    pub(super) miss_positions: Vec<usize>,
    pub(super) miss_row_ids: Vec<u64>,
}

/// Splits `row_ids` into memo hits (copied immediately into dense `0..hit_count`
/// buffers) and misses (returned with their original request positions).
pub(super) fn partition_memo_hits_and_misses(
    memo: &mut NgramRowMemo,
    row_ids: &[u64],
) -> PartitionedMemoLookup {
    let mut gathered_index_by_row = vec![0_i32; row_ids.len()];
    let mut hit_index_by_row_id: HashMap<u64, i32> = HashMap::with_capacity(row_ids.len() / 2);
    let (mut hit_packed_bytes, mut hit_scale_bytes, mut hit_bias_bytes) =
        (Vec::new(), Vec::new(), Vec::new());
    let mut miss_positions = Vec::with_capacity(row_ids.len());
    let mut miss_row_ids = Vec::with_capacity(row_ids.len());
    for (request_position, &row_id) in row_ids.iter().enumerate() {
        if let Some(&hit_index) = hit_index_by_row_id.get(&row_id) {
            gathered_index_by_row[request_position] = hit_index;
        } else if memo.lookup_row_into(
            row_id,
            &mut hit_packed_bytes,
            &mut hit_scale_bytes,
            &mut hit_bias_bytes,
        ) {
            let hit_index = hit_index_by_row_id.len() as i32;
            hit_index_by_row_id.insert(row_id, hit_index);
            gathered_index_by_row[request_position] = hit_index;
        } else {
            miss_positions.push(request_position);
            miss_row_ids.push(row_id);
        }
    }
    PartitionedMemoLookup {
        gathered_index_by_row,
        hit_distinct_count: hit_index_by_row_id.len(),
        hit_packed_bytes,
        hit_scale_bytes,
        hit_bias_bytes,
        miss_positions,
        miss_row_ids,
    }
}

/// Collects global row IDs in the exact dense order written into the miss staging
/// buffers by `build_ngram_storage_batch_plan`.
pub(super) fn collect_ordered_miss_global_row_ids(
    geometry: &NgramTableGeometry,
    plans: &[TouchedShardPlan<'_>],
) -> Vec<u64> {
    let total_rows: usize = plans.iter().map(|plan| plan.distinct_row_ids.len()).sum();
    let mut global_row_ids = Vec::with_capacity(total_rows);
    for plan in plans {
        let shard_first_row = geometry
            .shard_first_row(plan.shard_index)
            .expect("touched shard index must be in geometry bounds");
        for &local_row in &plan.distinct_row_ids {
            global_row_ids.push(shard_first_row + local_row as u64);
        }
    }
    global_row_ids
}

/// Inserts every completed miss row into `memo` using `layout`.
pub(super) fn populate_memo_from_completed_misses(
    memo: &mut NgramRowMemo,
    miss_global_row_ids: &[u64],
    layout: NgramRowByteLayout,
    miss_packed: &[u8],
    miss_scales: &[u8],
    miss_biases: &[u8],
) {
    for (row_offset, &global_row_id) in miss_global_row_ids.iter().enumerate() {
        let packed_start = row_offset * layout.packed_bytes;
        let scale_start = row_offset * layout.scale_bytes;
        let bias_start = row_offset * layout.bias_bytes;
        memo.insert_row(
            global_row_id,
            &miss_packed[packed_start..packed_start + layout.packed_bytes],
            &miss_scales[scale_start..scale_start + layout.scale_bytes],
            &miss_biases[bias_start..bias_start + layout.bias_bytes],
        );
    }
}

/// Deterministic fixed-seed Fisher-Yates shuffle spreading scattered storage
/// read requests across NVMe NAND channels while remaining reproducible.
pub(super) fn shuffle_storage_reads_deterministically(reads: &mut [StorageReadRequest]) {
    if reads.len() <= 2 {
        return;
    }
    let mut state = SHUFFLE_SEED ^ (reads.len() as u64);
    for swap_end in (1..reads.len()).rev() {
        state = splitmix64_next(state);
        let swap_target = (state as usize) % (swap_end + 1);
        reads.swap(swap_end, swap_target);
    }
}

/// Plans all touched n-gram shard reads into one contiguous destination buffer
/// laid out as `[packed_bytes | scale_staging | bias_staging]`. Narrow
/// `scales`/`biases` tensors (`<= 32` B/row) coalesce reads within 16 KiB so
/// nearby rows share one NVMe page read and scatter-extract in memory.
pub(super) fn build_ngram_storage_batch_plan(
    shards: &[NgramShard],
    plans: &[TouchedShardPlan<'_>],
    requested_row_count: usize,
) -> PlannedNgramStorageBatch {
    let (packed_byte_count, scale_byte_count, bias_byte_count) =
        total_plan_byte_counts(shards, plans);
    let mut reads = Vec::with_capacity(plans.len() * 3);
    let mut staging_cursor = 0_usize;
    let mut gathered_index_by_row = vec![0_i32; requested_row_count];
    let mut total_distinct_rows = 0_usize;

    for plan in plans {
        let shard = &shards[plan.shard_index];
        append_tensor_read_requests(
            &shard.packed_rows,
            &plan.distinct_row_ids,
            &mut staging_cursor,
            &mut reads,
        );
        let shard_base = total_distinct_rows as i32;
        for ((request_position, _), selected_index) in plan
            .shard_requests
            .iter()
            .zip(&plan.selected_row_index_by_token)
        {
            gathered_index_by_row[*request_position] = shard_base + selected_index;
        }
        total_distinct_rows += plan.distinct_row_ids.len();
    }

    let scale_extract_spans = append_coalesced_narrow_tensor_group(
        shards,
        plans,
        |shard| &shard.scales,
        &mut staging_cursor,
        &mut reads,
    );
    let bias_staging_offset_bytes = staging_cursor;
    let bias_extract_spans = append_coalesced_narrow_tensor_group(
        shards,
        plans,
        |shard| &shard.biases,
        &mut staging_cursor,
        &mut reads,
    );

    PlannedNgramStorageBatch {
        batch_plan: StorageReadBatchPlan {
            total_destination_bytes: staging_cursor,
            required_alignment: StorageReadAlignment::Any,
            reads,
        },
        gathered_index_by_row,
        total_distinct_rows,
        packed_byte_count,
        scale_byte_count,
        bias_byte_count,
        bias_staging_offset_bytes,
        scale_extract_spans,
        bias_extract_spans,
    }
}

/// Extracts exact row bytes from a gap-coalesced staging buffer into a dense
/// destination vector.
pub(super) fn extract_staging_spans(
    raw_staging_bytes: &[u8],
    spans: &[StagingSliceSpan],
    expected_byte_count: usize,
) -> Vec<u8> {
    let mut dense = Vec::with_capacity(expected_byte_count);
    for span in spans {
        let end = span.staging_offset_bytes + span.byte_count;
        dense.extend_from_slice(&raw_staging_bytes[span.staging_offset_bytes..end]);
    }
    dense
}

fn append_coalesced_narrow_tensor_group(
    shards: &[NgramShard],
    plans: &[TouchedShardPlan<'_>],
    select_descriptor: impl Fn(&NgramShard) -> &NgramTensorDescriptor,
    staging_cursor: &mut usize,
    reads: &mut Vec<StorageReadRequest>,
) -> Option<Vec<StagingSliceSpan>> {
    let mut spans = Vec::new();
    let mut used_gap_coalescing = false;
    for plan in plans {
        let descriptor = select_descriptor(&shards[plan.shard_index]);
        let merged = append_narrow_tensor_read_requests(
            descriptor,
            &plan.distinct_row_ids,
            staging_cursor,
            reads,
            &mut spans,
        );
        used_gap_coalescing |= merged;
    }
    used_gap_coalescing.then_some(spans)
}

fn append_narrow_tensor_read_requests(
    descriptor: &NgramTensorDescriptor,
    distinct_row_ids: &[usize],
    staging_cursor: &mut usize,
    reads: &mut Vec<StorageReadRequest>,
    spans: &mut Vec<StagingSliceSpan>,
) -> bool {
    let intervals = embedding_row_intervals(descriptor.layout, distinct_row_ids);
    if descriptor.layout.row_byte_count > NARROW_TENSOR_MAX_ROW_BYTES || intervals.len() <= 1 {
        append_uncoalesced_narrow_intervals(
            descriptor.file_id,
            &intervals,
            staging_cursor,
            reads,
            spans,
        );
        return false;
    }
    let mut did_coalesce_any_reads = false;
    let mut interval_index = 0_usize;
    while interval_index < intervals.len() {
        let (next_interval_index, did_coalesce_group) = coalesce_narrow_interval_group(
            descriptor.file_id,
            &intervals,
            interval_index,
            staging_cursor,
            reads,
            spans,
        );
        did_coalesce_any_reads |= did_coalesce_group;
        interval_index = next_interval_index;
    }
    did_coalesce_any_reads
}

fn append_uncoalesced_narrow_intervals(
    file_id: StorageFileId,
    intervals: &[runtime_integration::BoundedReadInterval],
    staging_cursor: &mut usize,
    reads: &mut Vec<StorageReadRequest>,
    spans: &mut Vec<StagingSliceSpan>,
) {
    for interval in intervals {
        reads.push(StorageReadRequest {
            file_id,
            file_offset_bytes: interval.source_file_offset,
            byte_count: interval.source_byte_count,
            destination_offset_bytes: *staging_cursor,
        });
        spans.push(StagingSliceSpan {
            staging_offset_bytes: *staging_cursor,
            byte_count: interval.source_byte_count,
        });
        *staging_cursor += interval.source_byte_count;
    }
}

fn coalesce_narrow_interval_group(
    file_id: StorageFileId,
    intervals: &[runtime_integration::BoundedReadInterval],
    start_index: usize,
    staging_cursor: &mut usize,
    reads: &mut Vec<StorageReadRequest>,
    spans: &mut Vec<StagingSliceSpan>,
) -> (usize, bool) {
    let group_start_file = intervals[start_index].source_file_offset;
    let mut group_end_file = group_start_file + intervals[start_index].source_byte_count as u64;
    let group_start_staging = *staging_cursor;
    spans.push(StagingSliceSpan {
        staging_offset_bytes: group_start_staging,
        byte_count: intervals[start_index].source_byte_count,
    });
    let mut did_coalesce_group = false;
    let mut candidate_index = start_index + 1;
    while candidate_index < intervals.len() {
        let candidate = &intervals[candidate_index];
        let Some(gap_bytes) = candidate.source_file_offset.checked_sub(group_end_file) else {
            break;
        };
        let Some(candidate_end) = candidate
            .source_file_offset
            .checked_add(candidate.source_byte_count as u64)
        else {
            break;
        };
        let Some(merged_bytes_u64) = candidate_end.checked_sub(group_start_file) else {
            break;
        };
        if gap_bytes <= NARROW_TENSOR_COALESCE_GAP_BYTES as u64
            && merged_bytes_u64 <= NARROW_TENSOR_MAX_MERGED_READ_BYTES as u64
        {
            let relative_offset = (candidate.source_file_offset - group_start_file) as usize;
            spans.push(StagingSliceSpan {
                staging_offset_bytes: group_start_staging + relative_offset,
                byte_count: candidate.source_byte_count,
            });
            group_end_file = candidate_end;
            did_coalesce_group = true;
            candidate_index += 1;
        } else {
            break;
        }
    }
    let group_bytes = (group_end_file - group_start_file) as usize;
    reads.push(StorageReadRequest {
        file_id,
        file_offset_bytes: group_start_file,
        byte_count: group_bytes,
        destination_offset_bytes: group_start_staging,
    });
    *staging_cursor += group_bytes;
    (candidate_index, did_coalesce_group)
}

fn total_plan_byte_counts(
    shards: &[NgramShard],
    plans: &[TouchedShardPlan<'_>],
) -> (usize, usize, usize) {
    let mut packed_byte_count = 0_usize;
    let mut scale_byte_count = 0_usize;
    let mut bias_byte_count = 0_usize;
    for plan in plans {
        let shard = &shards[plan.shard_index];
        let distinct_count = plan.distinct_row_ids.len();
        packed_byte_count += distinct_count * shard.packed_rows.layout.row_byte_count;
        scale_byte_count += distinct_count * shard.scales.layout.row_byte_count;
        bias_byte_count += distinct_count * shard.biases.layout.row_byte_count;
    }
    (packed_byte_count, scale_byte_count, bias_byte_count)
}

fn append_tensor_read_requests(
    descriptor: &NgramTensorDescriptor,
    distinct_row_ids: &[usize],
    destination_cursor: &mut usize,
    reads: &mut Vec<StorageReadRequest>,
) {
    let intervals = embedding_row_intervals(descriptor.layout, distinct_row_ids);
    for interval in intervals {
        reads.push(StorageReadRequest {
            file_id: descriptor.file_id,
            file_offset_bytes: interval.source_file_offset,
            byte_count: interval.source_byte_count,
            destination_offset_bytes: *destination_cursor,
        });
        *destination_cursor += interval.source_byte_count;
    }
}

pub(super) fn storage_error_to_execution_error(
    storage_error: StorageIoError,
) -> TextExecutionError {
    match storage_error {
        StorageIoError::ReadFailed { source, .. } => TextExecutionError::WeightSourceDescriptor {
            description: "failed to read coalesced n-gram table rows",
            source,
        },
        _ => TextExecutionError::InvalidInput {
            description: "invalid n-gram storage read batch plan",
        },
    }
}

pub(super) fn bytes_to_u32_words(raw_bytes: &[u8]) -> Vec<u32> {
    let (exact_chunks, remainder) = raw_bytes.as_chunks::<4>();
    let mut u32_words = Vec::with_capacity(raw_bytes.len().div_ceil(4));
    for &four_bytes in exact_chunks {
        u32_words.push(u32::from_le_bytes(four_bytes));
    }
    if !remainder.is_empty() {
        let mut tail_bytes = [0_u8; 4];
        tail_bytes[..remainder.len()].copy_from_slice(remainder);
        u32_words.push(u32::from_le_bytes(tail_bytes));
    }
    u32_words
}

#[cfg(test)]
#[path = "ngram_host_batch_tests.rs"]
mod ngram_host_batch_tests;
