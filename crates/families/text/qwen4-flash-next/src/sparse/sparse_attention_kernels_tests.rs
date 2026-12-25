use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    DEFAULT_SPLIT_K, SMALL_KEPT_SPLIT_K, SparseAttentionKernels, SparseBlockSdpaInputs,
    WIDE_KEPT_SPLIT_K, should_use_in_place_sparse_attention, split_k_for_kept_blocks,
};
use crate::sparse_attention_proof::{
    deterministic_proof_bf16, float_arrays_agree, proven_sparse_attention_kernels,
};

#[test]
fn should_select_adaptive_split_k_for_decode_and_verify_widths() {
    // Narrow decode (Q <= 2) uses WIDE_KEPT_SPLIT_K=32 at kept_blocks >= 128.
    assert_eq!(split_k_for_kept_blocks(512, 1), WIDE_KEPT_SPLIT_K);
    assert_eq!(split_k_for_kept_blocks(128, 2), WIDE_KEPT_SPLIT_K);
    assert_eq!(split_k_for_kept_blocks(127, 1), DEFAULT_SPLIT_K);
    // Wider verify (Q >= 3) stays at DEFAULT_SPLIT_K=16 to avoid reduce overhead.
    assert_eq!(split_k_for_kept_blocks(512, 3), DEFAULT_SPLIT_K);
    assert_eq!(split_k_for_kept_blocks(32, 3), DEFAULT_SPLIT_K);
    // Small kept counts fall back to SMALL_KEPT_SPLIT_K=4.
    assert_eq!(split_k_for_kept_blocks(31, 1), SMALL_KEPT_SPLIT_K);
    assert_eq!(split_k_for_kept_blocks(4, 3), SMALL_KEPT_SPLIT_K);
}

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

#[test]
fn should_gate_in_place_sparse_attention_at_exact_crossover_boundaries() {
    // 512 kept blocks * compress_ratio 4 = 2048 budget.
    // Single-row decode (Q = 1) crosses right above 2x budget = 4096;
    // multi-row verify (Q = 2..=16) crosses right above 1x budget = 2048;
    // prefill (Q > 16) crosses at 5x budget = 10240.
    assert!(!should_use_in_place_sparse_attention(1, 4096, 512, 4));
    assert!(should_use_in_place_sparse_attention(1, 4097, 512, 4));
    assert!(!should_use_in_place_sparse_attention(2, 2048, 512, 4));
    assert!(should_use_in_place_sparse_attention(2, 2049, 512, 4));
    assert!(!should_use_in_place_sparse_attention(4, 2048, 512, 4));
    assert!(should_use_in_place_sparse_attention(4, 2049, 512, 4));
    assert!(should_use_in_place_sparse_attention(8, 2304, 512, 4));
    assert!(should_use_in_place_sparse_attention(16, 4096, 512, 4));
    assert!(!should_use_in_place_sparse_attention(17, 10239, 512, 4));
    assert!(should_use_in_place_sparse_attention(17, 10240, 512, 4));
    assert!(!should_use_in_place_sparse_attention(512, 8192, 512, 4));
    assert!(should_use_in_place_sparse_attention(512, 10240, 512, 4));
    assert!(should_use_in_place_sparse_attention(512, 16000, 512, 4));
    assert!(!should_use_in_place_sparse_attention(0, 16000, 512, 4));
    assert!(!should_use_in_place_sparse_attention(3, 16000, 0, 4));
    assert!(!should_use_in_place_sparse_attention(3, 16000, 512, 0));
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_prove_sparse_attention_kernels_on_gpu() {
    let runtime = test_runtime();
    let proven = proven_sparse_attention_kernels(&runtime).expect("proof should run");
    assert!(
        proven.is_some(),
        "sparse attention decode kernels should match MLX reference on GPU"
    );
}

#[test]
#[file_serial]
fn should_return_none_when_sparse_attention_kernel_preconditions_fail() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let f32_queries = runtime.zeros(&[1, 4, 2, 64], MlxDtype::Float32).unwrap();
    let bf16_keys = runtime.zeros(&[1, 1, 8, 64], MlxDtype::BFloat16).unwrap();
    let complete_counts = runtime.array_from_i32(&[4, 4], &[2]).unwrap();
    let rejected_dtype = kernels
        .indexer_block_scores_direct(
            &runtime,
            &f32_queries,
            &bf16_keys,
            &complete_counts,
            8,
            0.125,
        )
        .expect("dtype mismatch returns Ok(None)");
    assert!(rejected_dtype.is_none());

    let too_many_queries = runtime.zeros(&[1, 4, 9, 64], MlxDtype::BFloat16).unwrap();
    let nine_counts = runtime.array_from_i32(&[4; 9], &[9]).unwrap();
    let rejected_q = kernels
        .indexer_block_scores_direct(
            &runtime,
            &too_many_queries,
            &bf16_keys,
            &nine_counts,
            8,
            0.125,
        )
        .expect("Q > 8 returns Ok(None) so prefill NAX or MLX GEMM handles wide queries");
    assert!(rejected_q.is_none());

    let bad_sdpa = kernels
        .sparse_block_sdpa(
            &runtime,
            &SparseBlockSdpaInputs {
                queries: &f32_queries,
                key_slab: &bf16_keys,
                value_slab: &bf16_keys,
                kept_blocks: &runtime.zeros(&[1, 2, 4], MlxDtype::UInt32).unwrap(),
                query_ends: &complete_counts,
                complete_counts: &complete_counts,
                compress_ratio: 4,
                attention_scale: 0.125,
            },
        )
        .expect("mismatched SDPA inputs return Ok(None)");
    assert!(bad_sdpa.is_none());
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_handle_non_divisible_kept_block_count_with_idle_upper_splits() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    // 33 kept blocks triggers SPLIT_K=16 with blocks_per_split=3, so splits 11..15
    // have block_start >= kept_block_count and must contribute zero without underflow.
    let queries = deterministic_proof_bf16(&runtime, &[1, 4, 1, 64], 0.5).unwrap();
    let key_slab = deterministic_proof_bf16(&runtime, &[1, 2, 160, 64], 1.7).unwrap();
    let value_slab = deterministic_proof_bf16(&runtime, &[1, 2, 160, 64], 2.9).unwrap();
    let kept_ids: Vec<i32> = (0..33).map(|block_index| 35 - block_index).collect();
    let kept_blocks = runtime
        .astype(
            &runtime.array_from_i32(&kept_ids, &[1, 1, 33]).unwrap(),
            MlxDtype::UInt32,
        )
        .unwrap();
    let query_ends = runtime.array_from_i32(&[144], &[1]).unwrap();
    let complete_counts = runtime.array_from_i32(&[36], &[1]).unwrap();
    let scale = (64.0_f32).sqrt().recip();
    let fused = kernels
        .sparse_block_sdpa(
            &runtime,
            &SparseBlockSdpaInputs {
                queries: &queries,
                key_slab: &key_slab,
                value_slab: &value_slab,
                kept_blocks: &kept_blocks,
                query_ends: &query_ends,
                complete_counts: &complete_counts,
                compress_ratio: 4,
                attention_scale: scale,
            },
        )
        .expect("kernel launches")
        .expect("geometry accepted");
    let mut mask_values = vec![0.0_f32; 144];
    for &block_id in &kept_ids {
        for sub in 0..4 {
            mask_values[(block_id * 4 + sub) as usize] = 1.0;
        }
    }
    let zero = runtime.zeros(&[1], MlxDtype::Float32).unwrap();
    let mask = runtime
        .greater(
            &runtime
                .array_from_f32(&mask_values, &[1, 1, 1, 144])
                .unwrap(),
            &zero,
        )
        .unwrap();
    let active_keys = runtime
        .slice(&key_slab, &[0, 0, 0, 0], &[1, 2, 144, 64], &[1, 1, 1, 1])
        .unwrap();
    let active_values = runtime
        .slice(&value_slab, &[0, 0, 0, 0], &[1, 2, 144, 64], &[1, 1, 1, 1])
        .unwrap();
    let reference = runtime
        .masked_scaled_dot_product_attention(&queries, &active_keys, &active_values, scale, &mask)
        .unwrap();
    let fused_f32 = runtime.astype(&fused, MlxDtype::Float32).unwrap();
    let reference_f32 = runtime.astype(&reference, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[&fused_f32, &reference_f32])
        .unwrap();
    assert!(
        float_arrays_agree(&fused_f32, &reference_f32, 1e-3).unwrap(),
        "non-divisible kept_block_count=33 with SPLIT_K=16 must match dense masked SDPA"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_contiguous_sparse_sdpa_bit_exact_with_paged_pool_across_block_boundaries() {
    use crate::sparse_attention_paged_kernels::{
        PAGED_SDPA_SKIP_PHYSICAL_SLOT, PagedSparseBlockSdpaInputs,
    };
    use crate::sparse_attention_proof::{
        build_permuted_paged_pool_from_case, build_sparse_sdpa_proof_case,
    };

    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    // 3 query rows straddling a block boundary (positions 30, 31, 32 -> query_ends 31, 32, 33;
    // complete_counts 7, 8, 8). Row 0 skips block 7 (not yet complete for row 0) via sentinel
    // and reads 3 tail tokens starting at offset 0 (positions 28..31); row 1 has 0 tail tokens;
    // row 2 reads 1 tail token starting at offset 4 (position 32).
    let kept_rows: [&[i32]; 3] = [&[5, 1, 7, 2], &[7, 0, 4, 3], &[7, 2, 6, 1]];
    let query_ends = [31, 32, 33];
    let complete_counts = [7, 8, 8];
    let proof_case = build_sparse_sdpa_proof_case(
        &runtime,
        40,
        &kept_rows,
        &query_ends,
        &complete_counts,
        [0.9, 1.8, 2.7],
    )
    .unwrap();
    let contiguous = kernels
        .sparse_block_sdpa(&runtime, &proof_case.as_inputs(4))
        .unwrap()
        .expect("contiguous sparse SDPA runs");

    // Pack blocks 0..8 into permuted physical slots (slot = 7 - block_id).
    let (key_pool, value_pool, _, _, _) =
        build_permuted_paged_pool_from_case(&runtime, &proof_case, &kept_rows, 8, 4).unwrap();
    // Tail slab covers positions 28..36 so row 0 uses offset 0 len 3, row 1 len 0, row 2 offset 4 len 1.
    let tail_key_slab = runtime
        .slice(
            &proof_case.key_slab,
            &[0, 0, 28, 0],
            &[1, 2, 36, 64],
            &[1, 1, 1, 1],
        )
        .unwrap();
    let tail_value_slab = runtime
        .slice(
            &proof_case.value_slab,
            &[0, 0, 28, 0],
            &[1, 2, 36, 64],
            &[1, 1, 1, 1],
        )
        .unwrap();
    let mut flat_slots: Vec<u32> = Vec::with_capacity(12);
    for (row_index, row) in kept_rows.iter().enumerate() {
        let row_complete = complete_counts[row_index];
        for &block_id in *row {
            if block_id >= row_complete {
                flat_slots.push(PAGED_SDPA_SKIP_PHYSICAL_SLOT);
            } else {
                flat_slots.push((7 - block_id) as u32);
            }
        }
    }
    let kept_physical_slots = runtime.array_from_u32(&flat_slots, &[1, 3, 4]).unwrap();
    let tail_counts = runtime.array_from_i32(&[3, 0, 1], &[3]).unwrap();
    let tail_offsets = runtime.array_from_i32(&[0, 0, 4], &[3]).unwrap();
    let paged = kernels
        .sparse_block_sdpa_paged(
            &runtime,
            &PagedSparseBlockSdpaInputs {
                queries: &proof_case.queries,
                key_pool: &key_pool,
                value_pool: &value_pool,
                tail_key_slab: &tail_key_slab,
                tail_value_slab: &tail_value_slab,
                kept_physical_slots: &kept_physical_slots,
                tail_counts: &tail_counts,
                tail_offsets: &tail_offsets,
                attention_scale: proof_case.scale,
            },
        )
        .unwrap()
        .expect("paged sparse SDPA runs");

    let contiguous_f32 = runtime.astype(&contiguous, MlxDtype::Float32).unwrap();
    let paged_f32 = runtime.astype(&paged, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[&contiguous_f32, &paged_f32])
        .unwrap();
    assert!(
        float_arrays_agree(&paged_f32, &contiguous_f32, 0.0).unwrap(),
        "paged sparse SDPA must match contiguous sparse SDPA bit-exact (0.00e0)"
    );
}

fn pack_identity_paged_pool(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    kv_heads: i32,
    complete_blocks: i32,
    compress_ratio: i32,
    head_dim: i32,
) -> (MlxArray, MlxArray) {
    let complete_tokens = complete_blocks * compress_ratio;
    let slab_len = slab.shape()[2];
    let complete_prefix = runtime
        .slice(
            slab,
            &[0, 0, 0, 0],
            &[1, kv_heads, complete_tokens, head_dim],
            &[1, 1, 1, 1],
        )
        .unwrap();
    let pool = runtime
        .transpose_axes(
            &runtime
                .reshape(
                    &complete_prefix,
                    &[kv_heads, complete_blocks, compress_ratio, head_dim],
                )
                .unwrap(),
            &[1, 0, 2, 3],
        )
        .unwrap();
    let tail_slab = runtime
        .slice(
            slab,
            &[0, 0, complete_tokens, 0],
            &[1, kv_heads, slab_len, head_dim],
            &[1, 1, 1, 1],
        )
        .unwrap();
    (pool, tail_slab)
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_contiguous_and_paged_sparse_sdpa_bit_exact_at_qwen4_serving_vec4_width() {
    use crate::sparse_attention_paged_kernels::PagedSparseBlockSdpaInputs;

    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let (query_heads, kv_heads, head_dim, compress_ratio) = (16, 2, 256, 4);
    let (complete_blocks, kept_count) = (40, 32);
    let slab_len = complete_blocks * compress_ratio + 8;
    let queries = deterministic_proof_bf16(&runtime, &[1, query_heads, 1, head_dim], 0.4).unwrap();
    let key_slab =
        deterministic_proof_bf16(&runtime, &[1, kv_heads, slab_len, head_dim], 1.2).unwrap();
    let value_slab =
        deterministic_proof_bf16(&runtime, &[1, kv_heads, slab_len, head_dim], 2.1).unwrap();
    let kept_ids: Vec<u32> = (0..kept_count as u32).map(|slot| 39 - slot).collect();
    let kept_blocks = runtime
        .array_from_u32(&kept_ids, &[1, 1, kept_count])
        .unwrap();
    let query_ends = runtime.array_from_i32(&[163], &[1]).unwrap();
    let complete_counts = runtime.array_from_i32(&[complete_blocks], &[1]).unwrap();
    let scale = (head_dim as f32).sqrt().recip();

    let contiguous = kernels
        .sparse_block_sdpa(
            &runtime,
            &SparseBlockSdpaInputs {
                queries: &queries,
                key_slab: &key_slab,
                value_slab: &value_slab,
                kept_blocks: &kept_blocks,
                query_ends: &query_ends,
                complete_counts: &complete_counts,
                compress_ratio,
                attention_scale: scale,
            },
        )
        .unwrap()
        .expect("contiguous vec4 D=256 SPLIT_K=16 sparse SDPA runs");
    let (key_pool, tail_key_slab) = pack_identity_paged_pool(
        &runtime,
        &key_slab,
        kv_heads,
        complete_blocks,
        compress_ratio,
        head_dim,
    );
    let (value_pool, tail_value_slab) = pack_identity_paged_pool(
        &runtime,
        &value_slab,
        kv_heads,
        complete_blocks,
        compress_ratio,
        head_dim,
    );
    let tail_counts = runtime.array_from_i32(&[3], &[1]).unwrap();
    let tail_offsets = runtime.array_from_i32(&[0], &[1]).unwrap();
    let paged = kernels
        .sparse_block_sdpa_paged(
            &runtime,
            &PagedSparseBlockSdpaInputs {
                queries: &queries,
                key_pool: &key_pool,
                value_pool: &value_pool,
                tail_key_slab: &tail_key_slab,
                tail_value_slab: &tail_value_slab,
                kept_physical_slots: &kept_blocks,
                tail_counts: &tail_counts,
                tail_offsets: &tail_offsets,
                attention_scale: scale,
            },
        )
        .unwrap()
        .expect("paged vec4 D=256 SPLIT_K=16 sparse SDPA runs");
    let contiguous_f32 = runtime.astype(&contiguous, MlxDtype::Float32).unwrap();
    let paged_f32 = runtime.astype(&paged, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[&contiguous_f32, &paged_f32])
        .unwrap();
    assert!(
        float_arrays_agree(&paged_f32, &contiguous_f32, 0.0).unwrap(),
        "paged and contiguous D=256 VEC_W=4 SPLIT_K=16 sparse SDPA must match bit-exact (0.00e0)"
    );
}

fn assert_contiguous_matches_paged_sdpa(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    inputs: &SparseBlockSdpaInputs<'_>,
    complete_blocks: i32,
    tail_count: i32,
) {
    use super::super::sparse_attention_paged_kernels::PagedSparseBlockSdpaInputs;

    let key_shape = inputs.key_slab.shape();
    let (kv_heads, head_dimension) = (key_shape[1], key_shape[3]);
    let contiguous = kernels
        .sparse_block_sdpa(runtime, inputs)
        .unwrap()
        .expect("contiguous sparse SDPA runs");
    let (key_pool, tail_key_slab) = pack_identity_paged_pool(
        runtime,
        inputs.key_slab,
        kv_heads,
        complete_blocks,
        inputs.compress_ratio,
        head_dimension,
    );
    let (value_pool, tail_value_slab) = pack_identity_paged_pool(
        runtime,
        inputs.value_slab,
        kv_heads,
        complete_blocks,
        inputs.compress_ratio,
        head_dimension,
    );
    let query_count = inputs.queries.shape()[2];
    let tail_counts = runtime
        .array_from_i32(&vec![tail_count; query_count as usize], &[query_count])
        .unwrap();
    let tail_offsets = runtime
        .array_from_i32(&vec![0_i32; query_count as usize], &[query_count])
        .unwrap();
    let paged = kernels
        .sparse_block_sdpa_paged(
            runtime,
            &PagedSparseBlockSdpaInputs {
                queries: inputs.queries,
                key_pool: &key_pool,
                value_pool: &value_pool,
                tail_key_slab: &tail_key_slab,
                tail_value_slab: &tail_value_slab,
                kept_physical_slots: inputs.kept_blocks,
                tail_counts: &tail_counts,
                tail_offsets: &tail_offsets,
                attention_scale: inputs.attention_scale,
            },
        )
        .unwrap()
        .expect("paged sparse SDPA runs");
    let contiguous_f32 = runtime.astype(&contiguous, MlxDtype::Float32).unwrap();
    let paged_f32 = runtime.astype(&paged, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[&contiguous_f32, &paged_f32])
        .unwrap();
    assert!(
        float_arrays_agree(&paged_f32, &contiguous_f32, 0.0).unwrap(),
        "paged and contiguous sparse SDPA must match bit-exact (0.00e0)"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_contiguous_and_paged_sparse_sdpa_bit_exact_for_wide_split_k_32() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    // Q = 1 with 129 kept blocks exercises WIDE_KEPT_SPLIT_K = 32 (uneven splits).
    let (kv_heads, complete_blocks, compress_ratio, head_dimension) =
        (2_i32, 132_i32, 4_i32, 256_i32);
    let capacity = complete_blocks * compress_ratio + 2;
    let queries = deterministic_proof_bf16(&runtime, &[1, 16, 1, head_dimension], 0.3).unwrap();
    let key_slab =
        deterministic_proof_bf16(&runtime, &[1, kv_heads, capacity, head_dimension], 1.1).unwrap();
    let value_slab =
        deterministic_proof_bf16(&runtime, &[1, kv_heads, capacity, head_dimension], 2.3).unwrap();
    let kept_ids: Vec<i32> = (0..129).map(|block_index| 131 - block_index).collect();
    let kept_blocks = runtime
        .astype(
            &runtime.array_from_i32(&kept_ids, &[1, 1, 129]).unwrap(),
            MlxDtype::UInt32,
        )
        .unwrap();
    let query_ends = runtime.array_from_i32(&[capacity], &[1]).unwrap();
    let complete_counts = runtime.array_from_i32(&[complete_blocks], &[1]).unwrap();
    let inputs = SparseBlockSdpaInputs {
        queries: &queries,
        key_slab: &key_slab,
        value_slab: &value_slab,
        kept_blocks: &kept_blocks,
        query_ends: &query_ends,
        complete_counts: &complete_counts,
        compress_ratio,
        attention_scale: (head_dimension as f32).sqrt().recip(),
    };
    assert_contiguous_matches_paged_sdpa(&runtime, &kernels, &inputs, complete_blocks, 2);
}

#[test]
#[file_serial]
fn should_reject_zero_kv_heads_in_paged_sparse_sdpa_without_panicking() {
    use super::super::sparse_attention_paged_kernels::PagedSparseBlockSdpaInputs;

    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let queries = runtime.zeros(&[1, 16, 1, 64], MlxDtype::BFloat16).unwrap();
    let empty_pool = runtime.zeros(&[4, 0, 4, 64], MlxDtype::BFloat16).unwrap();
    let empty_tail = runtime.zeros(&[1, 0, 4, 64], MlxDtype::BFloat16).unwrap();
    let kept = runtime.zeros(&[1, 1, 4], MlxDtype::UInt32).unwrap();
    let ones = runtime.array_from_i32(&[0], &[1]).unwrap();
    let declined = kernels
        .sparse_block_sdpa_paged(
            &runtime,
            &PagedSparseBlockSdpaInputs {
                queries: &queries,
                key_pool: &empty_pool,
                value_pool: &empty_pool,
                tail_key_slab: &empty_tail,
                tail_value_slab: &empty_tail,
                kept_physical_slots: &kept,
                tail_counts: &ones,
                tail_offsets: &ones,
                attention_scale: 0.125,
            },
        )
        .expect("zero kv_heads must return Ok(None) rather than panicking");
    assert!(declined.is_none());
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_indexer_scores_for_five_through_eight_queries_and_emit_ascending_topk() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let block_count = 64_i32;
    let block_keys = deterministic_proof_bf16(&runtime, &[1, 1, block_count, 128], 1.3).unwrap();
    let inv_sqrt_d = (128.0_f32).sqrt().recip();
    for query_count in [5_i32, 6_i32, 7_i32, 8_i32] {
        let queries = deterministic_proof_bf16(
            &runtime,
            &[1, 4, query_count, 128],
            0.4 + query_count as f32,
        )
        .unwrap();
        let complete_vec: Vec<i32> = (0..query_count)
            .map(|q_index| (block_count - 4 + q_index).min(block_count))
            .collect();
        let complete_counts = runtime
            .array_from_i32(&complete_vec, &[query_count])
            .unwrap();
        let direct = kernels
            .indexer_block_scores_direct(
                &runtime,
                &queries,
                &block_keys,
                &complete_counts,
                block_count,
                inv_sqrt_d,
            )
            .expect("direct indexer launches")
            .expect("Q=5..=8 accepted by direct indexer");
        let q_f32 = runtime.astype(&queries, MlxDtype::Float32).unwrap();
        let k_f32 = runtime.astype(&block_keys, MlxDtype::Float32).unwrap();
        let kt_f32 = runtime.transpose_axes(&k_f32, &[0, 1, 3, 2]).unwrap();
        let dots = runtime.matmul(&q_f32, &kt_f32).unwrap();
        let zero = runtime.zeros(&[1], MlxDtype::Float32).unwrap();
        let relu = runtime.maximum(&dots, &zero).unwrap();
        let summed = runtime.sum_axis(&relu, 1, false).unwrap();
        let scaled = runtime.multiply_scalar(&summed, inv_sqrt_d).unwrap();
        let block_ids = runtime
            .array_from_i32(&(0..block_count).collect::<Vec<_>>(), &[1, 1, block_count])
            .unwrap();
        let comp_col = runtime
            .reshape(&complete_counts, &[1, query_count, 1])
            .unwrap();
        let valid = runtime.less(&block_ids, &comp_col).unwrap();
        let neg_inf = runtime.array_from_f32(&[f32::NEG_INFINITY], &[1]).unwrap();
        let reference = runtime.where_select(&valid, &scaled, &neg_inf).unwrap();
        runtime.evaluate_arrays(&[&direct, &reference]).unwrap();
        assert!(
            float_arrays_agree(&direct, &reference, 1e-4).unwrap(),
            "Q={query_count} direct indexer scores must match float32 reference"
        );

        let kept = kernels
            .prefill
            .topk_block_indices(&runtime, &direct, 16)
            .expect("radix top-K runs")
            .expect("radix top-K accepted");
        let kept_i32 = runtime.astype(&kept, MlxDtype::Int32).unwrap();
        runtime.evaluate_arrays(&[&kept_i32]).unwrap();
        let kept_values = kept_i32.to_vec_i32().unwrap();
        for q_index in 0..query_count as usize {
            let row = &kept_values[q_index * 16..(q_index + 1) * 16];
            assert!(
                row.windows(2).all(|pair| pair[0] < pair[1]),
                "Q={query_count} row={q_index} top-K indices must be strictly ascending: {row:?}"
            );
        }
    }
}

#[path = "sparse_attention_double_buffer_tests.rs"]
mod sparse_attention_double_buffer_tests;
