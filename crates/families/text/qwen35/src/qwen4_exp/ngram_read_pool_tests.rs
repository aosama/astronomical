use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use tempfile::tempdir;

use super::{NgramReadPool, NgramTensorKind, TensorReadJob};
use crate::qwen3_5_core::model::disk_embedding_rows::DiskEmbeddingTable;
use crate::qwen3_5_core::model::embedding_row_reads::EmbeddingTableLayout;
use crate::qwen4_exp::ngram_table::NgramShard;

fn build_test_shard(directory: &Path, shard_index: usize, row_count: usize) -> NgramShard {
    let file_path = directory.join(format!("pool_shard_{shard_index}.bin"));
    let mut shard_payload = Vec::new();
    for row_index in 0..row_count {
        let word = ((shard_index as u32) << 16) | (row_index as u32);
        shard_payload.extend_from_slice(&word.to_le_bytes());
    }
    let scale_offset = shard_payload.len() as u64;
    for row_index in 0..row_count {
        let half = ((shard_index * 11 + row_index) as u16).to_le_bytes();
        shard_payload.extend_from_slice(&half);
    }
    let bias_offset = shard_payload.len() as u64;
    for row_index in 0..row_count {
        let half = ((shard_index * 19 + row_index + 3) as u16).to_le_bytes();
        shard_payload.extend_from_slice(&half);
    }
    let mut shard_file = File::create(&file_path).expect("create shard file");
    shard_file
        .write_all(&shard_payload)
        .expect("write shard bytes");
    shard_file.sync_all().expect("sync shard");
    NgramShard {
        packed_rows: DiskEmbeddingTable {
            shard_file: File::open(&file_path).expect("open packed"),
            layout: EmbeddingTableLayout {
                first_row_file_offset: 0,
                row_byte_count: 4,
                row_count,
            },
            stored_dtype: "U32".to_owned(),
            row_shape: vec![1],
        },
        scales: DiskEmbeddingTable {
            shard_file: File::open(&file_path).expect("open scales"),
            layout: EmbeddingTableLayout {
                first_row_file_offset: scale_offset,
                row_byte_count: 2,
                row_count,
            },
            stored_dtype: "BF16".to_owned(),
            row_shape: vec![1],
        },
        biases: DiskEmbeddingTable {
            shard_file: File::open(&file_path).expect("open biases"),
            layout: EmbeddingTableLayout {
                first_row_file_offset: bias_offset,
                row_byte_count: 2,
                row_count,
            },
            stored_dtype: "BF16".to_owned(),
            row_shape: vec![1],
        },
    }
}

#[test]
fn should_read_all_tensor_jobs_in_order_across_repeated_batches() {
    let temp_directory = tempdir().expect("tempdir");
    let shard_count = 12_usize;
    let shards = Arc::new(
        (0..shard_count)
            .map(|shard_index| build_test_shard(temp_directory.path(), shard_index, 8))
            .collect::<Vec<_>>(),
    );
    let read_pool = NgramReadPool::new(4);

    for batch_round in 0..3_usize {
        let mut jobs = Vec::new();
        for shard_index in 0..shard_count {
            let row_id = (shard_index + batch_round) % 8;
            for tensor_kind in [
                NgramTensorKind::PackedRows,
                NgramTensorKind::Scales,
                NgramTensorKind::Biases,
            ] {
                jobs.push(TensorReadJob {
                    shard_index,
                    tensor_kind,
                    distinct_row_ids: vec![row_id],
                });
            }
        }
        let tensor_buffers = read_pool
            .execute_jobs(&shards, jobs)
            .expect("pool batch read");
        assert_eq!(tensor_buffers.len(), shard_count * 3);
        for shard_index in 0..shard_count {
            let row_id = (shard_index + batch_round) % 8;
            let expected_word = ((shard_index as u32) << 16) | (row_id as u32);
            let expected_scale = (shard_index * 11 + row_id) as u16;
            let expected_bias = (shard_index * 19 + row_id + 3) as u16;
            assert_eq!(tensor_buffers[shard_index * 3], expected_word.to_le_bytes());
            assert_eq!(
                tensor_buffers[shard_index * 3 + 1],
                expected_scale.to_le_bytes()
            );
            assert_eq!(
                tensor_buffers[shard_index * 3 + 2],
                expected_bias.to_le_bytes()
            );
        }
    }
}

#[test]
fn should_handle_empty_and_single_job_batches() {
    let temp_directory = tempdir().expect("tempdir");
    let shards = Arc::new(vec![build_test_shard(temp_directory.path(), 0, 4)]);
    let read_pool = NgramReadPool::new(2);

    let empty_buffers = read_pool
        .execute_jobs(&shards, Vec::new())
        .expect("empty batch");
    assert!(empty_buffers.is_empty());

    let single_job_buffers = read_pool
        .execute_jobs(
            &shards,
            vec![TensorReadJob {
                shard_index: 0,
                tensor_kind: NgramTensorKind::PackedRows,
                distinct_row_ids: vec![2],
            }],
        )
        .expect("single batch");
    assert_eq!(single_job_buffers, vec![2_u32.to_le_bytes().to_vec()]);
}

#[test]
fn should_fall_back_inline_when_pool_has_zero_workers() {
    let temp_directory = tempdir().expect("tempdir");
    let shards = Arc::new(vec![
        build_test_shard(temp_directory.path(), 0, 4),
        build_test_shard(temp_directory.path(), 1, 4),
    ]);
    let zero_worker_pool = NgramReadPool::new(0);
    let inline_buffers = zero_worker_pool
        .execute_jobs(
            &shards,
            vec![
                TensorReadJob {
                    shard_index: 0,
                    tensor_kind: NgramTensorKind::PackedRows,
                    distinct_row_ids: vec![1],
                },
                TensorReadJob {
                    shard_index: 1,
                    tensor_kind: NgramTensorKind::Biases,
                    distinct_row_ids: vec![3],
                },
            ],
        )
        .expect("inline fallback");
    assert_eq!(inline_buffers[0], 1_u32.to_le_bytes());
    assert_eq!(inline_buffers[1], (19_u16 + 3 + 3).to_le_bytes());
}

#[test]
fn should_reject_out_of_range_shard_index() {
    let temp_directory = tempdir().expect("tempdir");
    let shards = Arc::new(vec![build_test_shard(temp_directory.path(), 0, 4)]);
    let read_pool = NgramReadPool::new(2);

    let out_of_range_outcome = read_pool.execute_jobs(
        &shards,
        vec![
            TensorReadJob {
                shard_index: 0,
                tensor_kind: NgramTensorKind::PackedRows,
                distinct_row_ids: vec![0],
            },
            TensorReadJob {
                shard_index: 99,
                tensor_kind: NgramTensorKind::Scales,
                distinct_row_ids: vec![0],
            },
        ],
    );
    assert!(out_of_range_outcome.is_err());
}
