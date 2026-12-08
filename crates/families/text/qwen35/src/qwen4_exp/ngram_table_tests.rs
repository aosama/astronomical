use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use engine_core::async_storage_io::{AsyncBlockReader, PosixPreadPool, StorageFileId};
use mlx_bridge::MlxDtype;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use serial_test::file_serial;
use tempfile::tempdir;
use text_generation::execution_error::TextExecutionError;

use super::{
    NgramShard, NgramTensorDescriptor, TouchedShardPlan, build_ngram_storage_batch_plan,
    safetensors_dtype_to_mlx, upload_coalesced_table,
};
use crate::qwen3_5_core::model::embedding_row_reads::{
    EmbeddingTableLayout, select_embedding_rows,
};

fn write_synthetic_shard(
    directory: &Path,
    shard_index: usize,
    row_count: usize,
    registered_files: &mut Vec<File>,
) -> NgramShard {
    let packed_row_bytes = 8_usize;
    let scale_row_bytes = 4_usize;
    let bias_row_bytes = 4_usize;
    let file_path = directory.join(format!("ngram_shard_{shard_index}.bin"));
    let mut payload = Vec::new();
    for row_index in 0..row_count {
        let base_word = ((shard_index as u32) << 16) | (row_index as u32);
        payload.extend_from_slice(&base_word.to_le_bytes());
        payload.extend_from_slice(&(base_word ^ 0xA5A5_5A5A).to_le_bytes());
    }
    let scale_offset = payload.len() as u64;
    for row_index in 0..row_count {
        let low = ((shard_index * 31 + row_index) as u16).to_le_bytes();
        let high = ((shard_index * 17 + row_index + 1) as u16).to_le_bytes();
        payload.extend_from_slice(&low);
        payload.extend_from_slice(&high);
    }
    let bias_offset = payload.len() as u64;
    for row_index in 0..row_count {
        let low = ((shard_index * 13 + row_index + 3) as u16).to_le_bytes();
        let high = ((shard_index * 7 + row_index + 5) as u16).to_le_bytes();
        payload.extend_from_slice(&low);
        payload.extend_from_slice(&high);
    }
    let mut file = File::create(&file_path).expect("create shard file");
    file.write_all(&payload).expect("write synthetic shard");
    file.sync_all().expect("sync shard");
    let register = |files: &mut Vec<File>| {
        let file_id = StorageFileId(files.len());
        files.push(File::open(&file_path).expect("open shard file"));
        file_id
    };
    let packed_file_id = register(registered_files);
    let scale_file_id = register(registered_files);
    let bias_file_id = register(registered_files);
    NgramShard {
        packed_rows: NgramTensorDescriptor {
            file_id: packed_file_id,
            layout: EmbeddingTableLayout {
                first_row_file_offset: 0,
                row_byte_count: packed_row_bytes,
                row_count,
            },
            stored_dtype: "U32".to_owned(),
            row_shape: vec![2],
        },
        scales: NgramTensorDescriptor {
            file_id: scale_file_id,
            layout: EmbeddingTableLayout {
                first_row_file_offset: scale_offset,
                row_byte_count: scale_row_bytes,
                row_count,
            },
            stored_dtype: "BF16".to_owned(),
            row_shape: vec![2],
        },
        biases: NgramTensorDescriptor {
            file_id: bias_file_id,
            layout: EmbeddingTableLayout {
                first_row_file_offset: bias_offset,
                row_byte_count: bias_row_bytes,
                row_count,
            },
            stored_dtype: "BF16".to_owned(),
            row_shape: vec![2],
        },
    }
}

#[test]
fn should_read_identical_coalesced_buffers_serially_and_in_parallel() {
    let temp_directory = tempdir().expect("tempdir");
    let shard_count = 10_usize;
    let rows_per_shard = 16_usize;
    let mut files = Vec::new();
    let shards: Vec<NgramShard> = (0..shard_count)
        .map(|shard_index| {
            write_synthetic_shard(
                temp_directory.path(),
                shard_index,
                rows_per_shard,
                &mut files,
            )
        })
        .collect();
    let registered_files = Arc::new(files);
    let mut requests_by_shard = vec![Vec::new(); shard_count];
    let mut request_position = 0_usize;
    for shard_requests in &mut requests_by_shard {
        for local_row in [11_i32, 2, 11, 5] {
            shard_requests.push((request_position, local_row));
            request_position += 1;
        }
    }
    let mut plans = Vec::new();
    for (shard_index, shard_requests) in requests_by_shard.iter().enumerate() {
        let local_rows: Vec<i32> = shard_requests
            .iter()
            .map(|(_, local_row)| *local_row)
            .collect();
        let selection = select_embedding_rows(&local_rows, rows_per_shard).expect("select rows");
        plans.push(TouchedShardPlan {
            shard_index,
            shard_requests,
            distinct_row_ids: selection.distinct_row_ids,
            selected_row_index_by_token: selection.selected_row_index_by_token,
        });
    }

    let planned = build_ngram_storage_batch_plan(&shards, &plans, request_position);
    let inline_pool = PosixPreadPool::new(0);
    let parallel_pool = PosixPreadPool::new(4);
    let serial_bytes = inline_pool
        .execute(&registered_files, planned.batch_plan.clone())
        .expect("serial execute");
    let pending_parallel = parallel_pool
        .issue(&registered_files, planned.batch_plan)
        .expect("parallel issue");
    let parallel_bytes = parallel_pool
        .finish(pending_parallel)
        .expect("parallel finish");

    assert_eq!(serial_bytes.as_slice(), parallel_bytes.as_slice());
    assert_eq!(planned.total_distinct_rows, shard_count * 3);
}

#[test]
#[file_serial]
fn should_deduplicate_repeated_rows_and_upload_coalesced_u32_and_bf16_tables() {
    let temp_directory = tempdir().expect("tempdir");
    let mut files = Vec::new();
    let shards = [
        write_synthetic_shard(temp_directory.path(), 0, 8, &mut files),
        write_synthetic_shard(temp_directory.path(), 1, 8, &mut files),
    ];
    let registered_files = Arc::new(files);
    let requests = [(0_usize, 5_i32), (1, 1), (2, 5)];
    let selection = select_embedding_rows(&[5, 1, 5], 8).expect("select rows");
    let plans = [TouchedShardPlan {
        shard_index: 1,
        shard_requests: &requests,
        distinct_row_ids: selection.distinct_row_ids,
        selected_row_index_by_token: selection.selected_row_index_by_token,
    }];
    let planned = build_ngram_storage_batch_plan(&shards, &plans, requests.len());
    let completed = PosixPreadPool::new(2)
        .execute(&registered_files, planned.batch_plan)
        .expect("read batch");
    let raw = completed.as_slice();
    let packed_slice = &raw[..planned.packed_byte_count];
    let scale_slice =
        &raw[planned.packed_byte_count..planned.packed_byte_count + planned.scale_byte_count];

    assert_eq!(planned.total_distinct_rows, 2);
    assert_eq!(planned.gathered_index_by_row, vec![1, 0, 1]);

    let runtime = test_runtime();
    let uploaded_packed = upload_coalesced_table(
        &runtime,
        packed_slice,
        planned.total_distinct_rows,
        &shards[1].packed_rows,
    )
    .expect("upload packed u32");
    let uploaded_scales = upload_coalesced_table(
        &runtime,
        scale_slice,
        planned.total_distinct_rows,
        &shards[1].scales,
    )
    .expect("upload scales bf16");

    assert_eq!(uploaded_packed.dtype(), MlxDtype::UInt32);
    assert_eq!(uploaded_packed.shape(), vec![2, 2]);
    assert_eq!(uploaded_scales.dtype(), MlxDtype::BFloat16);
    assert_eq!(uploaded_scales.shape(), vec![2, 2]);
}

#[test]
fn should_map_supported_safetensors_dtypes_and_reject_unsupported_ones() {
    assert_eq!(
        safetensors_dtype_to_mlx("U32").expect("U32"),
        MlxDtype::UInt32
    );
    assert_eq!(
        safetensors_dtype_to_mlx("BF16").expect("BF16"),
        MlxDtype::BFloat16
    );
    assert_eq!(
        safetensors_dtype_to_mlx("F16").expect("F16"),
        MlxDtype::Float16
    );
    assert_eq!(
        safetensors_dtype_to_mlx("F32").expect("F32"),
        MlxDtype::Float32
    );
    for unsupported_dtype in ["I8", "F64", "U8", ""] {
        assert!(matches!(
            safetensors_dtype_to_mlx(unsupported_dtype),
            Err(TextExecutionError::InvalidTensor { .. })
        ));
    }
}

#[test]
fn should_reject_out_of_range_local_row_when_selecting_ngram_shard_rows() {
    assert!(select_embedding_rows(&[-1], 8).is_err());
    assert!(select_embedding_rows(&[8], 8).is_err());
    assert!(select_embedding_rows(&[], 8).is_err());
}

#[test]
fn should_pack_little_endian_u32_words_for_aligned_unaligned_and_empty_slices() {
    use super::bytes_to_u32_words;

    assert!(bytes_to_u32_words(&[]).is_empty());
    assert_eq!(
        bytes_to_u32_words(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]),
        vec![0x4433_2211, 0x8877_6655]
    );
    assert_eq!(
        bytes_to_u32_words(&[0xAA, 0xBB, 0xCC, 0xDD, 0x01, 0x02]),
        vec![0xDDCC_BBAA, 0x0000_0201]
    );
    assert_eq!(bytes_to_u32_words(&[0x7F]), vec![0x0000_007F]);
}
