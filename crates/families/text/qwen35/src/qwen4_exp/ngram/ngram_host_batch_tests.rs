//! Unit tests for `ngram_host_batch`: deterministic shuffling, narrow-tensor
//! 16 KiB gap coalescing, 64 KiB read-cap splitting, and asymmetric staging
//! offsets.

use engine_core::async_storage_io::{StorageFileId, StorageReadRequest};

use crate::qwen3_5_core::model::embedding_row_reads::EmbeddingTableLayout;
use crate::qwen4_exp::ngram_table::{NgramShard, NgramTensorDescriptor};

use super::{
    NARROW_TENSOR_COALESCE_GAP_BYTES, NARROW_TENSOR_MAX_MERGED_READ_BYTES, TouchedShardPlan,
    build_ngram_storage_batch_plan, extract_staging_spans, shuffle_storage_reads_deterministically,
};

fn sample_requests(count: usize) -> Vec<StorageReadRequest> {
    (0..count)
        .map(|index| StorageReadRequest {
            file_id: StorageFileId(index % 4),
            file_offset_bytes: (index as u64) * 4096,
            byte_count: 80,
            destination_offset_bytes: index * 80,
        })
        .collect()
}

fn synthetic_descriptor(
    file_offset: u64,
    row_count: usize,
    row_byte_count: usize,
) -> NgramTensorDescriptor {
    NgramTensorDescriptor {
        file_id: StorageFileId(0),
        layout: EmbeddingTableLayout {
            first_row_file_offset: file_offset,
            row_count,
            row_byte_count,
        },
        stored_dtype: "BF16".to_owned(),
        row_shape: vec![row_byte_count / 2],
    }
}

#[test]
fn should_preserve_tiny_batches_and_deterministically_permute_larger_batches() {
    for tiny_len in [0_usize, 1, 2] {
        let original = sample_requests(tiny_len);
        let mut shuffled = original.clone();
        shuffle_storage_reads_deterministically(&mut shuffled);
        assert_eq!(shuffled, original);
    }

    let original = sample_requests(16);
    let mut first = original.clone();
    let mut second = original.clone();
    shuffle_storage_reads_deterministically(&mut first);
    shuffle_storage_reads_deterministically(&mut second);
    assert_eq!(first, second, "shuffle must be deterministic");
    assert_ne!(first, original, "shuffle must permute non-trivial batches");
    let mut sorted_offsets: Vec<u64> = first
        .iter()
        .map(|request| request.file_offset_bytes)
        .collect();
    sorted_offsets.sort_unstable();
    let expected_offsets: Vec<u64> = original
        .iter()
        .map(|request| request.file_offset_bytes)
        .collect();
    assert_eq!(sorted_offsets, expected_offsets);
}

#[test]
fn should_coalesce_narrow_tensor_reads_within_gap_and_track_bias_staging_offset() {
    let row_bytes = 8_usize;
    let rows_in_16k_gap = NARROW_TENSOR_COALESCE_GAP_BYTES / row_bytes;
    let shard = NgramShard {
        packed_rows: synthetic_descriptor(0, 100_000, 80),
        scales: synthetic_descriptor(10_000_000, 100_000, row_bytes),
        // Deliberately wider than 32 B/row so scales coalesce while biases do not.
        biases: synthetic_descriptor(20_000_000, 100_000, 40),
    };
    // Rows 0 and (rows_in_16k_gap + 1) sit at exact 16 KiB gap; row 20_000 exceeds gap.
    let distinct_row_ids = vec![0_usize, rows_in_16k_gap + 1, 20_000];
    let shard_requests = vec![
        (0_usize, 0_i32),
        (1, (rows_in_16k_gap + 1) as i32),
        (2, 20_000),
    ];
    let plan = TouchedShardPlan {
        shard_index: 0,
        shard_requests: &shard_requests,
        distinct_row_ids,
        selected_row_index_by_token: vec![0, 1, 2],
    };
    let planned = build_ngram_storage_batch_plan(&[shard], &[plan], 3);
    let spans = planned
        .scale_extract_spans
        .as_ref()
        .expect("narrow scales within 16 KiB gap should coalesce");
    assert!(planned.bias_extract_spans.is_none());
    assert_eq!(spans.len(), 3);
    assert!(
        planned.bias_staging_offset_bytes > planned.packed_byte_count + planned.scale_byte_count,
        "bias staging offset must advance past coalesced scale staging bytes"
    );
    assert_eq!(
        planned.batch_plan.total_destination_bytes,
        planned.bias_staging_offset_bytes + planned.bias_byte_count
    );

    let mut raw_staging = vec![0xAA_u8; planned.batch_plan.total_destination_bytes];
    for (row_index, span) in spans.iter().enumerate() {
        let marker = (row_index as u8) + 1;
        raw_staging[span.staging_offset_bytes..span.staging_offset_bytes + span.byte_count]
            .fill(marker);
    }
    let extracted = extract_staging_spans(&raw_staging, spans, planned.scale_byte_count);
    assert_eq!(extracted.len(), 3 * row_bytes);
    assert_eq!(&extracted[..row_bytes], &[1_u8; 8]);
    assert_eq!(&extracted[row_bytes..2 * row_bytes], &[2_u8; 8]);
    assert_eq!(&extracted[2 * row_bytes..], &[3_u8; 8]);
}

#[test]
fn should_split_narrow_coalesced_reads_at_max_merged_read_cap() {
    let row_bytes = 8_usize;
    let shard = NgramShard {
        packed_rows: synthetic_descriptor(0, 100_000, 80),
        scales: synthetic_descriptor(10_000_000, 100_000, row_bytes),
        biases: synthetic_descriptor(20_000_000, 100_000, row_bytes),
    };
    // Step every 12 KiB (1536 rows) across 8 steps -> 84 KiB total (> 64 KiB cap).
    let distinct_row_ids: Vec<usize> = (0..8).map(|step| step * 1536).collect();
    let shard_requests: Vec<(usize, i32)> = distinct_row_ids
        .iter()
        .enumerate()
        .map(|(position, &row)| (position, row as i32))
        .collect();
    let selected: Vec<i32> = (0..8).collect();
    let plan = TouchedShardPlan {
        shard_index: 0,
        shard_requests: &shard_requests,
        distinct_row_ids,
        selected_row_index_by_token: selected,
    };
    let planned = build_ngram_storage_batch_plan(&[shard], &[plan], 8);
    for read in &planned.batch_plan.reads {
        assert!(
            read.byte_count <= NARROW_TENSOR_MAX_MERGED_READ_BYTES,
            "coalesced read {} exceeded cap {}",
            read.byte_count,
            NARROW_TENSOR_MAX_MERGED_READ_BYTES
        );
    }
    assert!(planned.scale_extract_spans.is_some());
    assert!(planned.bias_extract_spans.is_some());
}

#[test]
fn should_keep_reads_uncoalesced_past_gap_or_row_width_threshold_and_handle_mixed_shards() {
    let row_bytes = 8_usize;
    let over_gap_row = (NARROW_TENSOR_COALESCE_GAP_BYTES / row_bytes) + 2;
    let shard_single = NgramShard {
        packed_rows: synthetic_descriptor(0, 100_000, 80),
        scales: synthetic_descriptor(10_000_000, 100_000, 32),
        biases: synthetic_descriptor(20_000_000, 100_000, 34),
    };
    let shard_mixed = NgramShard {
        packed_rows: synthetic_descriptor(0, 100_000, 80),
        scales: synthetic_descriptor(30_000_000, 100_000, 32),
        biases: synthetic_descriptor(40_000_000, 100_000, 34),
    };
    // Exact 32 B/row coalesces within gap; 34 B/row exceeds 32 B limit and stays uncoalesced.
    let single_requests = vec![(0_usize, 0_i32)];
    let mixed_requests = vec![(1_usize, 0_i32), (2, 10), (3, over_gap_row as i32)];
    let plans = vec![
        TouchedShardPlan {
            shard_index: 0,
            shard_requests: &single_requests,
            distinct_row_ids: vec![0],
            selected_row_index_by_token: vec![0],
        },
        TouchedShardPlan {
            shard_index: 1,
            shard_requests: &mixed_requests,
            distinct_row_ids: vec![0, 10, over_gap_row],
            selected_row_index_by_token: vec![0, 1, 2],
        },
    ];
    let planned = build_ngram_storage_batch_plan(&[shard_single, shard_mixed], &plans, 4);
    let scale_spans = planned
        .scale_extract_spans
        .as_ref()
        .expect("32 B/row scales across mixed shards should coalesce on shard 1");
    assert_eq!(scale_spans.len(), 4);
    assert!(
        planned.bias_extract_spans.is_none(),
        "34 B/row biases exceed narrow row threshold and must stay uncoalesced"
    );
}

#[test]
fn should_validate_uniform_row_layout_edges_and_map_storage_errors() {
    use engine_core::async_storage_io::StorageIoError;

    use super::{storage_error_to_execution_error, validated_uniform_row_layout};

    let empty = validated_uniform_row_layout(&[]).expect("empty shards allowed");
    assert_eq!(empty.total_bytes(), 0);

    let shard_a = NgramShard {
        packed_rows: synthetic_descriptor(0, 16, 80),
        scales: synthetic_descriptor(1000, 16, 8),
        biases: synthetic_descriptor(2000, 16, 8),
    };
    let mut mismatched_scales = shard_a.clone();
    mismatched_scales.scales.layout.row_byte_count = 16;
    assert!(validated_uniform_row_layout(&[shard_a.clone(), mismatched_scales]).is_err());

    let mut mismatched_biases = shard_a.clone();
    mismatched_biases.biases.layout.row_byte_count = 16;
    assert!(validated_uniform_row_layout(&[shard_a, mismatched_biases]).is_err());

    let read_err = storage_error_to_execution_error(StorageIoError::ReadFailed {
        file_id: 0,
        file_offset_bytes: 0,
        byte_count: 8,
        source: std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof"),
    });
    assert!(matches!(
        read_err,
        text_generation::execution_error::TextExecutionError::WeightSourceDescriptor { .. }
    ));

    let plan_err =
        storage_error_to_execution_error(StorageIoError::IncompleteBatch { remaining_reads: 1 });
    assert!(matches!(
        plan_err,
        text_generation::execution_error::TextExecutionError::InvalidInput { .. }
    ));
}
