use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    run_multi_query_gathered_sdpa, run_single_query_gathered_sdpa,
    should_use_gathered_sparse_attention, sorted_kept_block_token_indices,
};

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

fn deterministic_bf16(runtime: &MlxRuntime, shape: &[i32], seed: f32) -> mlx_bridge::MlxArray {
    let count: usize = shape.iter().map(|dim| *dim as usize).product();
    let values: Vec<f32> = (0..count)
        .map(|index| ((index as f32) * 0.037 + seed).sin() * 0.4)
        .collect();
    runtime
        .astype(
            &runtime.array_from_f32(&values, shape).unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap()
}

fn dense_reference_mask(
    runtime: &MlxRuntime,
    kept_blocks: &[Vec<i32>],
    query_ends: &[i32],
    key_count: i32,
    compress_ratio: i32,
) -> mlx_bridge::MlxArray {
    let query_count = kept_blocks.len();
    let mut mask = vec![false; query_count * key_count as usize];
    for (row_index, blocks) in kept_blocks.iter().enumerate() {
        let row_offset = row_index * key_count as usize;
        for &block_id in blocks {
            for sub in 0..compress_ratio {
                let token_pos = (block_id * compress_ratio + sub) as usize;
                mask[row_offset + token_pos] = true;
            }
        }
        let query_end = query_ends[row_index];
        let tail_start = (query_end / compress_ratio) * compress_ratio;
        for tail_pos in tail_start..query_end {
            mask[row_offset + tail_pos as usize] = true;
        }
    }
    let mask_f32: Vec<f32> = mask
        .iter()
        .map(|flag| if *flag { 1.0 } else { 0.0 })
        .collect();
    let float_arr = runtime
        .array_from_f32(&mask_f32, &[1, 1, query_count as i32, key_count])
        .unwrap();
    let zero = runtime.zeros(&[1], MlxDtype::Float32).unwrap();
    runtime.greater(&float_arr, &zero).unwrap()
}

#[test]
fn should_gate_gathered_qsa_at_exact_crossover_boundaries() {
    // 512 kept blocks * compress_ratio 4 = 2048 budget.
    assert!(!should_use_gathered_sparse_attention(1, 6144, 512, 4));
    assert!(should_use_gathered_sparse_attention(1, 6145, 512, 4));
    assert!(!should_use_gathered_sparse_attention(3, 18432, 512, 4));
    assert!(should_use_gathered_sparse_attention(3, 18433, 512, 4));
    assert!(!should_use_gathered_sparse_attention(0, 16000, 512, 4));
    assert!(!should_use_gathered_sparse_attention(17, 64000, 512, 4));
    assert!(!should_use_gathered_sparse_attention(1, 16000, 0, 4));
    assert!(!should_use_gathered_sparse_attention(1, 16000, 512, 0));
}

#[test]
#[file_serial]
fn should_match_dense_masked_sdpa_for_single_query_with_and_without_tail() {
    let runtime = test_runtime();
    let compress_ratio = 4;
    let scale = (64.0_f32).sqrt().recip();
    for key_count in [32, 35] {
        let queries = deterministic_bf16(&runtime, &[1, 4, 1, 64], 1.1);
        let keys = deterministic_bf16(&runtime, &[1, 2, key_count, 64], 2.3);
        let values = deterministic_bf16(&runtime, &[1, 2, key_count, 64], 3.7);
        // Deliberately unsorted kept blocks to verify chronological sorting.
        let blocks = vec![6, 1, 4, 2];
        let kept_blocks = runtime.array_from_i32(&blocks, &[1, 1, 4]).unwrap();
        let block_tokens =
            sorted_kept_block_token_indices(&runtime, &kept_blocks, 1, compress_ratio).unwrap();
        let gathered = run_single_query_gathered_sdpa(
            &runtime,
            &queries,
            &keys,
            &values,
            &block_tokens,
            key_count,
            compress_ratio,
            scale,
        )
        .unwrap();
        let ref_mask =
            dense_reference_mask(&runtime, &[blocks], &[key_count], key_count, compress_ratio);
        let reference = runtime
            .masked_scaled_dot_product_attention(&queries, &keys, &values, scale, &ref_mask)
            .unwrap();
        let gathered_f32 = runtime.astype(&gathered, MlxDtype::Float32).unwrap();
        let reference_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
        runtime
            .evaluate_arrays(&[&gathered_f32, &reference_f32])
            .unwrap();
        let max_diff = gathered_f32
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(reference_f32.to_vec_f32().unwrap().iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 1e-4,
            "single-query gathered QSA diverged by {max_diff} for key_count={key_count}"
        );
    }
}

#[test]
#[file_serial]
fn should_match_dense_masked_sdpa_for_multi_row_verify_crossing_block_boundary() {
    let runtime = test_runtime();
    let compress_ratio = 4;
    let key_count = 35;
    let scale = (64.0_f32).sqrt().recip();
    let queries = deterministic_bf16(&runtime, &[1, 4, 3, 64], 0.5);
    let keys = deterministic_bf16(&runtime, &[1, 2, key_count, 64], 1.7);
    let values = deterministic_bf16(&runtime, &[1, 2, key_count, 64], 2.9);
    // 3 verify rows ending at 33 (tail 1), 34 (tail 2), 35 (tail 3).
    let query_ends_vec = vec![33, 34, 35];
    let complete_counts_vec = vec![8, 8, 8];
    let blocks = vec![vec![7, 0, 5, 2], vec![6, 3, 1, 4], vec![7, 6, 2, 0]];
    let flat_blocks: Vec<i32> = blocks.iter().flatten().copied().collect();
    let kept_blocks = runtime.array_from_i32(&flat_blocks, &[1, 3, 4]).unwrap();
    let query_ends = runtime.array_from_i32(&query_ends_vec, &[3]).unwrap();
    let complete_counts = runtime.array_from_i32(&complete_counts_vec, &[3]).unwrap();
    let block_tokens =
        sorted_kept_block_token_indices(&runtime, &kept_blocks, 3, compress_ratio).unwrap();
    let gathered = run_multi_query_gathered_sdpa(
        &runtime,
        &queries,
        &keys,
        &values,
        &block_tokens,
        &query_ends,
        &complete_counts,
        compress_ratio,
        scale,
    )
    .unwrap();
    let ref_mask = dense_reference_mask(
        &runtime,
        &blocks,
        &query_ends_vec,
        key_count,
        compress_ratio,
    );
    let reference = runtime
        .masked_scaled_dot_product_attention(&queries, &keys, &values, scale, &ref_mask)
        .unwrap();
    let gathered_f32 = runtime.astype(&gathered, MlxDtype::Float32).unwrap();
    let reference_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[&gathered_f32, &reference_f32])
        .unwrap();
    let max_diff = gathered_f32
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(reference_f32.to_vec_f32().unwrap().iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-4,
        "multi-row gathered QSA diverged by {max_diff}"
    );
}

#[test]
#[file_serial]
fn should_match_dense_masked_sdpa_for_multi_row_when_compress_ratio_is_one() {
    let runtime = test_runtime();
    let compress_ratio = 1;
    let key_count = 16;
    let scale = (64.0_f32).sqrt().recip();
    let queries = deterministic_bf16(&runtime, &[1, 4, 2, 64], 0.9);
    let keys = deterministic_bf16(&runtime, &[1, 2, key_count, 64], 1.4);
    let values = deterministic_bf16(&runtime, &[1, 2, key_count, 64], 2.1);
    let query_ends_vec = vec![15, 16];
    let complete_counts_vec = vec![15, 16];
    let blocks = vec![vec![14, 2, 9, 5], vec![15, 1, 8, 3]];
    let flat_blocks: Vec<i32> = blocks.iter().flatten().copied().collect();
    let kept_blocks = runtime.array_from_i32(&flat_blocks, &[1, 2, 4]).unwrap();
    let query_ends = runtime.array_from_i32(&query_ends_vec, &[2]).unwrap();
    let complete_counts = runtime.array_from_i32(&complete_counts_vec, &[2]).unwrap();
    let block_tokens =
        sorted_kept_block_token_indices(&runtime, &kept_blocks, 2, compress_ratio).unwrap();
    let gathered = run_multi_query_gathered_sdpa(
        &runtime,
        &queries,
        &keys,
        &values,
        &block_tokens,
        &query_ends,
        &complete_counts,
        compress_ratio,
        scale,
    )
    .unwrap();
    let ref_mask = dense_reference_mask(
        &runtime,
        &blocks,
        &query_ends_vec,
        key_count,
        compress_ratio,
    );
    let reference = runtime
        .masked_scaled_dot_product_attention(&queries, &keys, &values, scale, &ref_mask)
        .unwrap();
    let gathered_f32 = runtime.astype(&gathered, MlxDtype::Float32).unwrap();
    let reference_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[&gathered_f32, &reference_f32])
        .unwrap();
    let max_diff = gathered_f32
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(reference_f32.to_vec_f32().unwrap().iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-4,
        "compress_ratio=1 multi-row gathered QSA diverged by {max_diff}"
    );
}
