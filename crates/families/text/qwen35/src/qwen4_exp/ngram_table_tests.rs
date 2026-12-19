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
    extract_staging_spans, safetensors_dtype_to_mlx, upload_coalesced_table,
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
    let extracted_scales = planned
        .scale_extract_spans
        .as_deref()
        .map(|spans| extract_staging_spans(raw, spans, planned.scale_byte_count));
    let scale_slice = extracted_scales.as_deref().unwrap_or_else(|| {
        &raw[planned.packed_byte_count..planned.packed_byte_count + planned.scale_byte_count]
    });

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

#[test]
fn should_round_trip_ngram_rows_through_memo_across_cold_mixed_and_warm_lookups() {
    use crate::qwen4_exp::ngram_host_batch::{
        partition_memo_hits_and_misses, populate_memo_from_completed_misses,
    };
    use crate::qwen4_exp::ngram_row_memo::{NgramRowByteLayout, NgramRowMemo};

    let layout = NgramRowByteLayout {
        packed_bytes: 8,
        scale_bytes: 4,
        bias_bytes: 4,
    };
    let mut memo = NgramRowMemo::with_set_count(layout, 4);

    // Cold batch: [10, 20, 10] -> all misses.
    let cold = partition_memo_hits_and_misses(&mut memo, &[10, 20, 10]);
    assert_eq!(cold.hit_distinct_count, 0);
    assert_eq!(cold.miss_positions, vec![0, 1, 2]);
    assert_eq!(cold.miss_row_ids, vec![10, 20, 10]);

    // Populate distinct missed rows [10, 20].
    let miss_packed = [10_u8; 8].into_iter().chain([20_u8; 8]).collect::<Vec<_>>();
    let miss_scales = [11_u8; 4].into_iter().chain([21_u8; 4]).collect::<Vec<_>>();
    let miss_biases = [12_u8; 4].into_iter().chain([22_u8; 4]).collect::<Vec<_>>();
    populate_memo_from_completed_misses(
        &mut memo,
        &[10, 20],
        layout,
        &miss_packed,
        &miss_scales,
        &miss_biases,
    );

    // Mixed batch: [30, 10, 20, 10] -> hits 10 (idx 0) and 20 (idx 1), misses 30 (pos 0).
    let mixed = partition_memo_hits_and_misses(&mut memo, &[30, 10, 20, 10]);
    assert_eq!(mixed.hit_distinct_count, 2);
    assert_eq!(mixed.miss_positions, vec![0]);
    assert_eq!(mixed.miss_row_ids, vec![30]);
    assert_eq!(mixed.gathered_index_by_row[1], 0);
    assert_eq!(mixed.gathered_index_by_row[2], 1);
    assert_eq!(mixed.gathered_index_by_row[3], 0);
    assert_eq!(&mixed.hit_packed_bytes[..8], &[10_u8; 8]);
    assert_eq!(&mixed.hit_packed_bytes[8..16], &[20_u8; 8]);
    assert_eq!(&mixed.hit_scale_bytes[..4], &[11_u8; 4]);
    assert_eq!(&mixed.hit_bias_bytes[4..8], &[22_u8; 4]);

    // Warm batch: [20, 10, 20] -> 100% memo hit, zero misses.
    let warm = partition_memo_hits_and_misses(&mut memo, &[20, 10, 20]);
    assert_eq!(warm.hit_distinct_count, 2);
    assert!(warm.miss_row_ids.is_empty());
    assert_eq!(warm.gathered_index_by_row, vec![0, 1, 0]);
}

fn build_synthetic_two_shard_ngram_table()
-> (tempfile::TempDir, crate::qwen4_exp::ngram_table::NgramTable) {
    use std::sync::{Mutex, OnceLock};

    use crate::qwen4_exp::ngram_hashing::NgramHashTables;
    use crate::qwen4_exp::ngram_host_batch::validated_uniform_row_layout;
    use crate::qwen4_exp::ngram_row_memo::NgramRowMemo;
    use crate::qwen4_exp::ngram_table::{NgramTable, NgramTableShards};
    use crate::qwen4_exp::ngram_table_geometry::NgramTableGeometry;

    let temp_directory = tempdir().expect("tempdir");
    let mut files = Vec::new();
    let shards = vec![
        write_synthetic_shard(temp_directory.path(), 0, 8, &mut files),
        write_synthetic_shard(temp_directory.path(), 1, 8, &mut files),
    ];
    let row_layout = validated_uniform_row_layout(&shards).expect("uniform layout");

    let mut mismatched = shards.clone();
    mismatched[1].packed_rows.layout.row_byte_count += 4;
    assert!(validated_uniform_row_layout(&mismatched).is_err());

    let mut architecture =
        crate::qwen3_5_core::qwen4_exp_config_test_support::frozen_flash_next_config()
            .qwen4_exp_architecture()
            .expect("flash-next arch");
    architecture.ngram_vocabulary_size_base = 3;
    architecture.ngram_vocabulary_size_alignment = 16;
    architecture.ngram_table_shard_count = 2;
    architecture.ngram_heads_per_order = 1;
    architecture.ngram_size = 2;
    let geometry = NgramTableGeometry::for_architecture(&architecture);
    assert_eq!(geometry.shard_count(), 2);
    assert_eq!(geometry.shard_row_count(0), 8);
    assert_eq!(geometry.shard_row_count(1), 8);

    let hash_tables = NgramHashTables::new(
        vec![1, 1],
        geometry.head_vocabulary_sizes().to_vec(),
        geometry.head_row_offsets().to_vec(),
        1,
        0,
    );
    let direct_files = Arc::new(
        files
            .iter()
            .map(|file| file.try_clone().expect("clone direct test descriptor"))
            .collect::<Vec<_>>(),
    );
    let macos_file_cache_files = Arc::new(files);
    assert!(
        !Arc::ptr_eq(&direct_files, &macos_file_cache_files),
        "descriptor sets must be distinct Arc allocations so toggle assertions are non-vacuous"
    );
    let table = NgramTable {
        shards: NgramTableShards {
            direct_files,
            macos_file_cache_files,
            bypass_macos_file_cache: std::sync::atomic::AtomicBool::new(true),
            shards,
            quantization_group_size: 64,
            quantization_bits: 4,
        },
        geometry,
        hash_tables,
        row_layout,
        read_pool: OnceLock::new(),
        row_memo: Mutex::new(NgramRowMemo::with_set_count(row_layout, 4)),
    };
    (temp_directory, table)
}

fn expected_synthetic_row_words(row_id: u64) -> [u32; 2] {
    let shard_index = (row_id / 8) as u32;
    let local_row = (row_id % 8) as u32;
    let base_word = (shard_index << 16) | local_row;
    [base_word, base_word ^ 0xA5A5_5A5A]
}

#[test]
fn should_serve_identical_rows_across_cold_mixed_duplicate_and_warm_ngram_table_reads() {
    let (_temp_directory, table) = build_synthetic_two_shard_ngram_table();

    let cold = table.prepare_rows_on_host(&[2, 10], 1).expect("cold read");
    assert_eq!(cold.total_distinct_rows, 2);

    let mixed_rows = [13_u64, 2, 13, 10, 5, 2, 5];
    let mixed = table
        .prepare_rows_on_host(&mixed_rows, 1)
        .expect("mixed hit/miss read");
    assert_eq!(mixed.total_distinct_rows, 4);
    for (position, &row_id) in mixed_rows.iter().enumerate() {
        let gathered = mixed.gathered_index_by_row[position] as usize;
        assert_eq!(
            &mixed.packed_words[gathered * 2..gathered * 2 + 2],
            &expected_synthetic_row_words(row_id)
        );
    }

    let warm = table
        .prepare_rows_on_host(&mixed_rows, 1)
        .expect("warm read");
    assert_eq!(warm.total_distinct_rows, 4);
    for (position, &row_id) in mixed_rows.iter().enumerate() {
        let gathered = warm.gathered_index_by_row[position] as usize;
        assert_eq!(
            &warm.packed_words[gathered * 2..gathered * 2 + 2],
            &expected_synthetic_row_words(row_id)
        );
    }
}

#[test]
fn should_toggle_macos_file_cache_descriptors_and_reject_out_of_range_rows() {
    let (_temp_directory, table) = build_synthetic_two_shard_ngram_table();
    assert!(Arc::ptr_eq(
        table.active_registered_files(),
        &table.shards.direct_files
    ));
    assert!(!Arc::ptr_eq(
        table.active_registered_files(),
        &table.shards.macos_file_cache_files
    ));

    table.set_bypass_macos_file_cache(false);
    assert!(Arc::ptr_eq(
        table.active_registered_files(),
        &table.shards.macos_file_cache_files
    ));
    assert!(!Arc::ptr_eq(
        table.active_registered_files(),
        &table.shards.direct_files
    ));
    let macos_file_cache_mode_rows = [1_u64, 7, 9, 15];
    let macos_file_cache_mode_read = table
        .prepare_rows_on_host(&macos_file_cache_mode_rows, 1)
        .expect("macos_file_cache descriptor read");
    assert_eq!(macos_file_cache_mode_read.total_distinct_rows, 4);
    for (position, &row_id) in macos_file_cache_mode_rows.iter().enumerate() {
        let gathered = macos_file_cache_mode_read.gathered_index_by_row[position] as usize;
        assert_eq!(
            &macos_file_cache_mode_read.packed_words[gathered * 2..gathered * 2 + 2],
            &expected_synthetic_row_words(row_id)
        );
    }

    table.set_bypass_macos_file_cache(true);
    assert!(Arc::ptr_eq(
        table.active_registered_files(),
        &table.shards.direct_files
    ));
    assert!(table.issue_rows_on_host(&[999_999], 1).is_err());
}
