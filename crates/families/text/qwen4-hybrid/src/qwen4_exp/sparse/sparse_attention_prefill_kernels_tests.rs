use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    DEFAULT_NAX_INDEXER_B_TILE, DEFAULT_NAX_INDEXER_Q_TILE, DEFAULT_NAX_PREFILL_Q_TILE,
    DEFAULT_NAX_PREFILL_TILE_KEYS, PrefillIndexerBlockScoreInputs, SparseAttentionPrefillKernels,
    select_fitting_heads_per_simd,
};
use crate::qwen4_exp::sparse_attention_kernels::{SparseAttentionKernels, SparseBlockSdpaInputs};
use crate::qwen4_exp::sparse_attention_proof::{
    build_qwen4_nax_sdpa_proof_case, build_sparse_sdpa_proof_case, deterministic_proof_bf16,
    float_arrays_agree, prove_prefill_indexer_nax_kernel, prove_prefill_kernels,
    prove_prefill_sdpa_nax_schedule, prove_topk_block_indices_for_rows,
    reference_composed_indexer_scores,
};

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

#[test]
fn should_select_largest_fitting_heads_per_simd_dividing_gqa_ratio() {
    assert_eq!(select_fitting_heads_per_simd(4, 8), 4);
    assert_eq!(select_fitting_heads_per_simd(2, 8), 2);
    assert_eq!(select_fitting_heads_per_simd(1, 8), 1);
    assert_eq!(select_fitting_heads_per_simd(4, 2), 2);
    assert_eq!(select_fitting_heads_per_simd(4, 3), 1);
    assert_eq!(select_fitting_heads_per_simd(0, 8), 1);
}

fn assert_prefill_routing_and_precondition_refusals(
    runtime: &MlxRuntime,
    all_kernels: &SparseAttentionKernels,
    kernels: &SparseAttentionPrefillKernels,
) {
    let owned_kept: Vec<Vec<i32>> = (0..17)
        .map(|row| vec![row % 5, (row + 2) % 6 + 6, 12, 14])
        .collect();
    let kept_rows: Vec<&[i32]> = owned_kept.iter().map(Vec::as_slice).collect();
    let query_ends: Vec<i32> = (0..17).map(|row| 60 + (row % 4)).collect();
    let proof_case = build_sparse_sdpa_proof_case(
        runtime,
        72,
        &kept_rows,
        &query_ends,
        &[15; 17],
        [0.9, 1.7, 2.5],
    )
    .expect("proof case builds");
    let fused = all_kernels
        .sparse_block_sdpa(runtime, &proof_case.as_inputs(4))
        .expect("Q=17 routes to prefill kernel cleanly");
    assert!(
        proof_case
            .verify_against_dense(runtime, fused, &kept_rows, &query_ends, 4)
            .expect("verification runs")
    );

    let bf16_scores = runtime.zeros(&[1, 4, 16], MlxDtype::BFloat16).unwrap();
    assert!(
        kernels
            .topk_block_indices(runtime, &bf16_scores, 4)
            .unwrap()
            .is_none()
    );
    let f32_single_row = runtime.zeros(&[1, 1, 16], MlxDtype::Float32).unwrap();
    assert!(
        kernels
            .topk_block_indices(runtime, &f32_single_row, 4)
            .unwrap()
            .is_some()
    );
    let f32_small_scores = runtime.zeros(&[1, 4, 4], MlxDtype::Float32).unwrap();
    assert!(
        kernels
            .topk_block_indices(runtime, &f32_small_scores, 4)
            .unwrap()
            .is_none()
    );

    let f32_queries = runtime.zeros(&[1, 16, 4, 64], MlxDtype::Float32).unwrap();
    let bf16_keys = runtime.zeros(&[1, 2, 64, 64], MlxDtype::BFloat16).unwrap();
    let counts = runtime.array_from_i32(&[16; 4], &[4]).unwrap();
    assert!(
        kernels
            .sparse_block_sdpa_prefill(
                runtime,
                &SparseBlockSdpaInputs {
                    queries: &f32_queries,
                    key_slab: &bf16_keys,
                    value_slab: &bf16_keys,
                    kept_blocks: &runtime.zeros(&[1, 4, 4], MlxDtype::UInt32).unwrap(),
                    query_ends: &counts,
                    complete_counts: &counts,
                    compress_ratio: 4,
                    attention_scale: 0.125,
                },
            )
            .unwrap()
            .is_none()
    );
}

fn assert_radix_topk_register_and_ties(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) {
    for (query_count, block_count, kept_count) in [(1, 4_093, 512), (9, 4_093, 512)] {
        assert!(
            prove_topk_block_indices_for_rows(
                runtime,
                kernels,
                query_count,
                block_count,
                kept_count
            )
            .expect("topk proof runs")
        );
    }

    let tied_scores = runtime
        .full(&[1, 9, 1_024], 2.5_f32, MlxDtype::Float32)
        .unwrap();
    let tied_selected = kernels
        .topk_block_indices(runtime, &tied_scores, 512)
        .unwrap()
        .unwrap();
    let tied_i32 = runtime.astype(&tied_selected, MlxDtype::Int32).unwrap();
    runtime.evaluate_arrays(&[&tied_i32]).unwrap();
    let flat_indices = tied_i32.to_vec_i32().unwrap();
    let expected_row: Vec<i32> = (0..512).collect();
    for row_index in 0..9 {
        assert_eq!(
            &flat_indices[row_index * 512..(row_index + 1) * 512],
            expected_row.as_slice()
        );
    }
}

fn assert_radix_topk_streaming_boundaries(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) {
    let tiny_scores = runtime
        .array_from_f32(&[1.0, 2.0, 3.0], &[1, 1, 3])
        .unwrap();
    assert!(
        kernels
            .topk_block_indices(runtime, &tiny_scores, 0)
            .unwrap()
            .is_none()
    );
    assert!(
        kernels
            .topk_block_indices(runtime, &tiny_scores, 4)
            .unwrap()
            .is_none()
    );

    for (block_count, kept_count) in [(5_usize, 4_i32), (16_384, 16), (16_385, 16)] {
        let mut score_values: Vec<f32> = (0..block_count)
            .map(|block_index| -10.0 + ((block_index * 7_919) % 1_009) as f32 * 1e-3)
            .collect();
        let mut planted: Vec<usize> = (0..kept_count as usize)
            .map(|rank| {
                if rank == 0 {
                    block_count - 1
                } else {
                    (rank * 997) % (block_count - 1)
                }
            })
            .collect();
        planted.sort_unstable();
        planted.dedup();
        while planted.len() < kept_count as usize {
            let candidate = planted.len();
            if !planted.contains(&candidate) {
                planted.push(candidate);
            }
        }
        planted.sort_unstable();
        for (rank, &winner_index) in planted.iter().enumerate() {
            score_values[winner_index] = 100.0 + rank as f32;
        }
        let scores = runtime
            .array_from_f32(&score_values, &[1, 1, block_count as i32])
            .unwrap();
        let kept = kernels
            .topk_block_indices(runtime, &scores, kept_count)
            .unwrap()
            .unwrap();
        let kept_i32 = runtime.astype(&kept, MlxDtype::Int32).unwrap();
        runtime.evaluate_arrays(&[&kept_i32]).unwrap();
        let actual: Vec<usize> = kept_i32
            .to_vec_i32()
            .unwrap()
            .into_iter()
            .map(|value| value as usize)
            .collect();
        assert_eq!(actual, planted);
    }
}

fn gpu_supports_nax_sparse_prefill(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) -> bool {
    match prove_prefill_sdpa_nax_schedule(
        runtime,
        kernels,
        DEFAULT_NAX_PREFILL_Q_TILE,
        DEFAULT_NAX_PREFILL_TILE_KEYS,
    ) {
        Ok(matched) => {
            assert!(matched);
            true
        }
        Err(runtime_error) if runtime_error.to_string().contains("Unable to load kernel") => false,
        Err(runtime_error) => panic!("unexpected NAX sparse prefill proof error: {runtime_error}"),
    }
}

fn assert_nax_prefill_sdpa_refusals(runtime: &MlxRuntime, kernels: &SparseAttentionPrefillKernels) {
    let small_kept: [&[i32]; 2] = [&[0, 1, 2, 3], &[1, 2, 3, 4]];
    let small_case = build_sparse_sdpa_proof_case(
        runtime,
        28,
        &small_kept,
        &[20, 21],
        &[5, 5],
        [1.0, 2.0, 3.0],
    )
    .unwrap();
    assert!(
        kernels
            .sparse_block_sdpa_prefill_nax_with_schedule(runtime, &small_case.as_inputs(4), 2, 32)
            .unwrap()
            .is_none()
    );
    let qwen4_small = build_qwen4_nax_sdpa_proof_case(
        runtime,
        28,
        &small_kept,
        &[20, 21],
        &[5, 5],
        [1.0, 2.0, 3.0],
    )
    .unwrap();
    assert!(
        kernels
            .sparse_block_sdpa_prefill_nax_with_schedule(runtime, &qwen4_small.as_inputs(4), 4, 32)
            .unwrap()
            .is_none()
    );
    let oversized_kept = runtime.zeros(&[1, 2, 513], MlxDtype::UInt32).unwrap();
    let mut oversized_inputs = qwen4_small.as_inputs(4);
    oversized_inputs.kept_blocks = &oversized_kept;
    assert!(
        kernels
            .sparse_block_sdpa_prefill_nax_with_schedule(runtime, &oversized_inputs, 2, 32)
            .unwrap()
            .is_none()
    );
}

fn assert_nax_prefill_sdpa_dispatch(
    runtime: &MlxRuntime,
    kernels: &mut SparseAttentionPrefillKernels,
) {
    assert!(!kernels.is_nax_prefill_enabled());
    kernels.set_nax_prefill_enabled(true);
    let kept_five: [&[i32]; 5] = [
        &[9, 1, 6, 3, 4],
        &[10, 1, 6, 3, 5],
        &[11, 0, 7, 2, 8],
        &[12, 0, 7, 13, 14],
        &[15, 2, 4, 8, 10],
    ];
    let ends_five = [64, 65, 66, 67, 68];
    let counts_five = [16, 16, 16, 16, 17];
    let scalar_case = build_sparse_sdpa_proof_case(
        runtime,
        72,
        &kept_five,
        &ends_five,
        &counts_five,
        [1.1, 2.2, 3.3],
    )
    .unwrap();
    let scalar_out = kernels
        .sparse_block_sdpa_prefill(runtime, &scalar_case.as_inputs(4))
        .unwrap();
    assert!(
        scalar_case
            .verify_against_dense(runtime, scalar_out, &kept_five, &ends_five, 4)
            .unwrap()
    );

    if !gpu_supports_nax_sparse_prefill(runtime, kernels) {
        return;
    }
    let owned_37: Vec<Vec<i32>> = (0..37)
        .map(|row| {
            let base = if row < 12 { 0 } else { (row / 4) * 3 };
            (0..16)
                .map(|kept_index| (base + kept_index * 2 + (row % 3)) % 40)
                .collect()
        })
        .collect();
    let kept_37: Vec<&[i32]> = owned_37.iter().map(Vec::as_slice).collect();
    let ends_37: Vec<i32> = (0..37).map(|row| 160 + row).collect();
    let counts_37: Vec<i32> = ends_37.iter().map(|end| end / 4).collect();
    let case_37 = build_qwen4_nax_sdpa_proof_case(
        runtime,
        208,
        &kept_37,
        &ends_37,
        &counts_37,
        [0.6, 1.9, 2.8],
    )
    .unwrap();
    let fused_37 = kernels
        .sparse_block_sdpa_prefill(runtime, &case_37.as_inputs(4))
        .unwrap();
    assert!(
        case_37
            .verify_against_dense_with_tolerance(runtime, fused_37, &kept_37, &ends_37, 4, 2e-3)
            .unwrap()
    );
}

fn assert_nax_prefill_indexer_refusals(runtime: &MlxRuntime) {
    let mut kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    assert!(!kernels.is_nax_indexer_enabled());
    let queries = deterministic_proof_bf16(runtime, &[1, 4, 16, 128], 0.3).unwrap();
    let keys = deterministic_proof_bf16(runtime, &[1, 1, 32, 128], 0.5).unwrap();
    let complete_counts = runtime.array_from_i32(&[16; 16], &[16]).unwrap();
    let inv_sqrt_d = (128.0_f32).sqrt().recip();
    let valid_inputs = PrefillIndexerBlockScoreInputs {
        queries: &queries,
        block_keys: &keys,
        complete_counts: &complete_counts,
        block_count: 32,
        inverse_sqrt_head_dimension: inv_sqrt_d,
    };

    assert!(!kernels.can_score_indexer_blocks_prefill_nax(&queries, &keys));
    assert!(
        kernels
            .indexer_block_scores_prefill_nax(runtime, &valid_inputs)
            .unwrap()
            .is_none()
    );

    kernels.set_nax_indexer_enabled(true);
    assert!(kernels.can_score_indexer_blocks_prefill_nax(&queries, &keys));

    let queries_small = deterministic_proof_bf16(runtime, &[1, 4, 8, 128], 0.3).unwrap();
    let complete_small = runtime.array_from_i32(&[8; 8], &[8]).unwrap();
    assert!(!kernels.can_score_indexer_blocks_prefill_nax(&queries_small, &keys));
    assert!(
        kernels
            .indexer_block_scores_prefill_nax(
                runtime,
                &PrefillIndexerBlockScoreInputs {
                    queries: &queries_small,
                    block_keys: &keys,
                    complete_counts: &complete_small,
                    block_count: 32,
                    inverse_sqrt_head_dimension: inv_sqrt_d,
                },
            )
            .unwrap()
            .is_none()
    );

    let q_dim96 = deterministic_proof_bf16(runtime, &[1, 4, 16, 96], 0.3).unwrap();
    let k_dim96 = deterministic_proof_bf16(runtime, &[1, 1, 32, 96], 0.5).unwrap();
    assert!(!kernels.can_score_indexer_blocks_prefill_nax(&q_dim96, &k_dim96));
    assert!(
        kernels
            .indexer_block_scores_prefill_nax_with_tile(runtime, &valid_inputs, (64, 64))
            .unwrap()
            .is_none()
    );

    let q_f32 = runtime.astype(&queries, MlxDtype::Float32).unwrap();
    assert!(!kernels.can_score_indexer_blocks_prefill_nax(&q_f32, &keys));
    assert!(
        kernels
            .indexer_block_scores_prefill_nax_with_tile(
                runtime,
                &PrefillIndexerBlockScoreInputs {
                    block_count: 33,
                    ..valid_inputs
                },
                (DEFAULT_NAX_INDEXER_Q_TILE, DEFAULT_NAX_INDEXER_B_TILE),
            )
            .unwrap()
            .is_none()
    );
}

fn assert_nax_prefill_indexer_tiles_and_edges(
    runtime: &MlxRuntime,
    kernels: &mut SparseAttentionPrefillKernels,
) {
    match prove_prefill_indexer_nax_kernel(runtime, kernels) {
        Ok(true) => {}
        Ok(false) => panic!("NAX prefill indexer parity failed on M5 GPU"),
        Err(error) if error.to_string().contains("Unable to load kernel") => return,
        Err(error) => panic!("unexpected NAX prefill indexer proof error: {error}"),
    }
    kernels.set_nax_indexer_enabled(true);

    let queries_d64 = deterministic_proof_bf16(runtime, &[1, 4, 19, 64], 0.23).unwrap();
    let keys_d64 = deterministic_proof_bf16(runtime, &[1, 1, 64, 64], 0.91).unwrap();
    let comp_vec_d64: Vec<i32> = (0..19)
        .map(|row| if row < 5 { 0 } else { row * 2 })
        .collect();
    let comp_d64 = runtime.array_from_i32(&comp_vec_d64, &[19]).unwrap();
    let inputs_d64 = PrefillIndexerBlockScoreInputs {
        queries: &queries_d64,
        block_keys: &keys_d64,
        complete_counts: &comp_d64,
        block_count: 41,
        inverse_sqrt_head_dimension: (64.0_f32).sqrt().recip(),
    };
    let nax_d64 = kernels
        .indexer_block_scores_prefill_nax(runtime, &inputs_d64)
        .unwrap()
        .unwrap();
    let ref_d64 = reference_composed_indexer_scores(runtime, &inputs_d64, "d64").unwrap();
    runtime.evaluate_arrays(&[&nax_d64, &ref_d64]).unwrap();
    assert!(float_arrays_agree(&nax_d64, &ref_d64, 1e-4).unwrap());

    let queries_min = deterministic_proof_bf16(runtime, &[1, 4, 9, 128], 0.5).unwrap();
    let keys_min = deterministic_proof_bf16(runtime, &[1, 1, 1, 128], 0.8).unwrap();
    let comp_min = runtime
        .array_from_i32(&[0, 1, 1, 0, 1, 1, 0, 1, 1], &[9])
        .unwrap();
    let inputs_min = PrefillIndexerBlockScoreInputs {
        queries: &queries_min,
        block_keys: &keys_min,
        complete_counts: &comp_min,
        block_count: 1,
        inverse_sqrt_head_dimension: (128.0_f32).sqrt().recip(),
    };
    let nax_min = kernels
        .indexer_block_scores_prefill_nax(runtime, &inputs_min)
        .unwrap()
        .unwrap();
    let ref_min = reference_composed_indexer_scores(runtime, &inputs_min, "min").unwrap();
    runtime.evaluate_arrays(&[&nax_min, &ref_min]).unwrap();
    assert!(float_arrays_agree(&nax_min, &ref_min, 1e-4).unwrap());

    let queries_d128 = deterministic_proof_bf16(runtime, &[1, 4, 33, 128], 1.5).unwrap();
    let keys_d128 = deterministic_proof_bf16(runtime, &[1, 1, 65, 128], 2.2).unwrap();
    let zero_comp = runtime.array_from_i32(&[0; 33], &[33]).unwrap();
    let masked_all = kernels
        .indexer_block_scores_prefill_nax_with_tile(
            runtime,
            &PrefillIndexerBlockScoreInputs {
                queries: &queries_d128,
                block_keys: &keys_d128,
                complete_counts: &zero_comp,
                block_count: 65,
                inverse_sqrt_head_dimension: (128.0_f32).sqrt().recip(),
            },
            (16, 32),
        )
        .unwrap()
        .unwrap();
    runtime.evaluate_arrays(&[&masked_all]).unwrap();
    assert!(
        masked_all
            .to_vec_f32()
            .unwrap()
            .into_iter()
            .all(|s| s == f32::NEG_INFINITY)
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_prove_prefill_sparse_sdpa_topk_nax_indexer_and_refusals_on_gpu() {
    let runtime = test_runtime();
    let all_kernels = SparseAttentionKernels::declare().expect("all kernels declare");
    let mut prefill_kernels = SparseAttentionPrefillKernels::declare().expect("prefill kernels");
    assert!(prove_prefill_kernels(&runtime, &prefill_kernels).expect("proof runs"));

    assert_prefill_routing_and_precondition_refusals(&runtime, &all_kernels, &prefill_kernels);
    assert_radix_topk_register_and_ties(&runtime, &prefill_kernels);
    assert_radix_topk_streaming_boundaries(&runtime, &prefill_kernels);
    assert_nax_prefill_indexer_refusals(&runtime);
    assert_nax_prefill_sdpa_refusals(&runtime, &prefill_kernels);
    assert_nax_prefill_sdpa_dispatch(&runtime, &mut prefill_kernels);
    assert_nax_prefill_indexer_tiles_and_edges(&runtime, &mut prefill_kernels);
}
