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

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_prove_prefill_sparse_attention_and_topk_kernels_on_gpu() {
    let runtime = test_runtime();
    let kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    assert!(
        prove_prefill_kernels(&runtime, &kernels).expect("proof runs"),
        "prefill sparse SDPA and radix top-K must match MLX reference on GPU"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_route_more_than_sixteen_queries_to_prefill_sparse_sdpa_on_gpu() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let owned_kept: Vec<Vec<i32>> = (0..17)
        .map(|row| vec![row % 5, (row + 2) % 6 + 6, 12, 14])
        .collect();
    let kept_rows: Vec<&[i32]> = owned_kept.iter().map(Vec::as_slice).collect();
    let query_ends: Vec<i32> = (0..17).map(|row| 60 + (row % 4)).collect();
    let complete_counts = vec![15; 17];
    let proof_case = build_sparse_sdpa_proof_case(
        &runtime,
        72,
        &kept_rows,
        &query_ends,
        &complete_counts,
        [0.9, 1.7, 2.5],
    )
    .expect("proof case builds");
    let fused = kernels
        .sparse_block_sdpa(&runtime, &proof_case.as_inputs(4))
        .expect("Q=17 routes to prefill kernel cleanly");
    assert!(
        proof_case
            .verify_against_dense(&runtime, fused, &kept_rows, &query_ends, 4)
            .expect("verification runs"),
        "Q=17 dispatch through sparse_block_sdpa must match dense masked SDPA on GPU"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_return_none_when_prefill_sparse_kernel_preconditions_fail() {
    let runtime = test_runtime();
    let kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    let bf16_scores = runtime.zeros(&[1, 4, 16], MlxDtype::BFloat16).unwrap();
    assert!(
        kernels
            .topk_block_indices(&runtime, &bf16_scores, 4)
            .expect("non-f32 scores return Ok(None)")
            .is_none()
    );
    let f32_single_row = runtime.zeros(&[1, 1, 16], MlxDtype::Float32).unwrap();
    assert!(
        kernels
            .topk_block_indices(&runtime, &f32_single_row, 4)
            .expect("Q = 1 executes through TG=1024 radix top-K")
            .is_some()
    );
    let f32_small_scores = runtime.zeros(&[1, 4, 4], MlxDtype::Float32).unwrap();
    assert!(
        kernels
            .topk_block_indices(&runtime, &f32_small_scores, 4)
            .expect("B <= KEPT returns Ok(None)")
            .is_none()
    );
    let f32_queries = runtime.zeros(&[1, 16, 4, 64], MlxDtype::Float32).unwrap();
    let bf16_keys = runtime.zeros(&[1, 2, 64, 64], MlxDtype::BFloat16).unwrap();
    let counts = runtime.array_from_i32(&[16; 4], &[4]).unwrap();
    assert!(
        kernels
            .sparse_block_sdpa_prefill(
                &runtime,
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
            .expect("bad prefill SDPA inputs return Ok(None)")
            .is_none()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_exact_topk_for_single_row_register_cached_and_streaming_paths() {
    let runtime = test_runtime();
    let kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    // Uneven register-cached row (`4093 <= 16384`), wide prefill row (`Q = 9`, TG = 256),
    // and streaming row (`16500 > 16384`, bypassing register cache at `Q = 1`, TG = 1024).
    for (query_count, block_count, kept_count) in
        [(1, 4_093, 512), (9, 4_093, 512), (1, 16_500, 512)]
    {
        assert!(
            prove_topk_block_indices_for_rows(
                &runtime,
                &kernels,
                query_count,
                block_count,
                kept_count,
            )
            .expect("topk proof runs"),
            "topk_block_indices must be exact for Q={query_count}, B={block_count}, KEPT={kept_count}"
        );
    }

    // Multi-step tie-break boundary on TG = 256 (`KEPT = 512 > TG = 256`, all-equal
    // scores across `Q = 9` rows) must emit exact strictly ascending `0..512`.
    let tied_scores = runtime
        .full(&[1, 9, 1_024], 2.5_f32, MlxDtype::Float32)
        .unwrap();
    let tied_selected = kernels
        .topk_block_indices(&runtime, &tied_scores, 512)
        .expect("tied topk runs")
        .expect("tied topk accepted");
    let tied_i32 = runtime.astype(&tied_selected, MlxDtype::Int32).unwrap();
    runtime.evaluate_arrays(&[&tied_i32]).unwrap();
    let flat_indices = tied_i32.to_vec_i32().unwrap();
    let expected_row: Vec<i32> = (0..512).collect();
    for row_index in 0..9 {
        assert_eq!(
            &flat_indices[row_index * 512..(row_index + 1) * 512],
            expected_row.as_slice(),
            "all-tied TG=256 topk row {row_index} must emit strictly ascending 0..512"
        );
    }
}

/// Probes whether this macOS GPU can load Metal 4 NAX `matmul2d` kernels.
/// On non-M5 Apple Silicon runners (M1–M4), Metal declines kernel loading with
/// `Unable to load kernel`; production serving falls back to scalar via
/// `proven_sparse_attention_kernels`, and NAX-only assertions skip cleanly.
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
            assert!(
                matched,
                "NAX sparse prefill SDPA (Q_TILE=4, TILE_KEYS=32) must match dense masked SDPA"
            );
            true
        }
        Err(runtime_error) if runtime_error.to_string().contains("Unable to load kernel") => false,
        Err(runtime_error) => panic!("unexpected NAX sparse prefill proof error: {runtime_error}"),
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_dense_masked_sdpa_for_nax_prefill_and_uneven_tails() {
    let runtime = test_runtime();
    let kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    if !gpu_supports_nax_sparse_prefill(&runtime, &kernels) {
        return;
    }
    // Uneven 37-query span with 16 kept blocks, full/zero/partial overlap, and
    // varying tail counts (0..3) across block boundaries.
    let owned_kept: Vec<Vec<i32>> = (0..37)
        .map(|row| {
            let base = if row < 12 { 0 } else { (row / 4) * 3 };
            (0..16)
                .map(|kept_index| (base + kept_index * 2 + (row % 3)) % 40)
                .collect()
        })
        .collect();
    let kept_rows: Vec<&[i32]> = owned_kept.iter().map(Vec::as_slice).collect();
    let query_ends: Vec<i32> = (0..37).map(|row| 160 + row).collect();
    let complete_counts: Vec<i32> = query_ends.iter().map(|end| end / 4).collect();
    let proof_case = build_qwen4_nax_sdpa_proof_case(
        &runtime,
        208,
        &kept_rows,
        &query_ends,
        &complete_counts,
        [0.6, 1.9, 2.8],
    )
    .expect("37-row proof case builds");
    let fused = kernels
        .sparse_block_sdpa_prefill_nax_with_schedule(
            &runtime,
            &proof_case.as_inputs(4),
            DEFAULT_NAX_PREFILL_Q_TILE,
            DEFAULT_NAX_PREFILL_TILE_KEYS,
        )
        .expect("NAX 37-row launch succeeds");
    assert!(
        proof_case
            .verify_against_dense_with_tolerance(&runtime, fused, &kept_rows, &query_ends, 4, 2e-3)
            .expect("37-row verification runs"),
        "NAX 37-row sparse SDPA must match dense masked SDPA"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_return_none_from_nax_prefill_when_geometry_or_schedule_is_unsupported() {
    let runtime = test_runtime();
    let kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    let kept_rows: [&[i32]; 2] = [&[0, 1, 2, 3], &[1, 2, 3, 4]];
    let query_ends = [20, 21];
    // D=64, GQA=2 is outside the NAX D=256, GQA=8 contract.
    let small_case = build_sparse_sdpa_proof_case(
        &runtime,
        28,
        &kept_rows,
        &query_ends,
        &[5, 5],
        [1.0, 2.0, 3.0],
    )
    .expect("small case builds");
    assert!(
        kernels
            .sparse_block_sdpa_prefill_nax_with_schedule(&runtime, &small_case.as_inputs(4), 4, 32)
            .expect("unsupported shape returns Ok(None)")
            .is_none()
    );
    // Unsupported schedule on valid Qwen 4 geometry returns Ok(None).
    let qwen4_case = build_qwen4_nax_sdpa_proof_case(
        &runtime,
        28,
        &kept_rows,
        &query_ends,
        &[5, 5],
        [1.0, 2.0, 3.0],
    )
    .expect("qwen4 case builds");
    assert!(
        kernels
            .sparse_block_sdpa_prefill_nax_with_schedule(&runtime, &qwen4_case.as_inputs(4), 8, 32)
            .expect("unsupported schedule returns Ok(None)")
            .is_none()
    );
    // `kept_block_count > 512` exceeds the SRAM hash-table capacity and declines NAX.
    let oversized_kept = runtime
        .zeros(&[1, 2, 513], MlxDtype::UInt32)
        .expect("oversized kept_blocks builds");
    let mut oversized_inputs = qwen4_case.as_inputs(4);
    oversized_inputs.kept_blocks = &oversized_kept;
    assert!(
        kernels
            .sparse_block_sdpa_prefill_nax_with_schedule(&runtime, &oversized_inputs, 4, 32)
            .expect("kept_block_count > 512 returns Ok(None)")
            .is_none()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_dispatch_nax_when_enabled_and_fall_back_to_scalar_on_non_nax_geometry() {
    let runtime = test_runtime();
    let mut kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    assert!(!kernels.is_nax_prefill_enabled());
    kernels.set_nax_prefill_enabled(true);
    assert!(kernels.is_nax_prefill_enabled());

    let kept_rows: [&[i32]; 5] = [
        &[9, 1, 6, 3, 4],
        &[10, 1, 6, 3, 5],
        &[11, 0, 7, 2, 8],
        &[12, 0, 7, 13, 14],
        &[15, 2, 4, 8, 10],
    ];
    let query_ends = [64, 65, 66, 67, 68];
    let complete_counts = [16, 16, 16, 16, 17];
    // Non-NAX geometry (`D = 64, GQA = 2`) transparently falls back to scalar
    // on every macOS GPU regardless of Metal 4 NAX support.
    let scalar_case = build_sparse_sdpa_proof_case(
        &runtime,
        72,
        &kept_rows,
        &query_ends,
        &complete_counts,
        [1.1, 2.2, 3.3],
    )
    .expect("scalar case builds");
    let scalar_output = kernels
        .sparse_block_sdpa_prefill(&runtime, &scalar_case.as_inputs(4))
        .expect("scalar fallback succeeds");
    assert!(
        scalar_case
            .verify_against_dense(&runtime, scalar_output, &kept_rows, &query_ends, 4)
            .expect("scalar fallback verification runs")
    );

    if !gpu_supports_nax_sparse_prefill(&runtime, &kernels) {
        return;
    }
    // On Metal 4 NAX GPUs, Qwen 4 geometry routes through NAX and matches dense masked SDPA.
    let qwen4_case = build_qwen4_nax_sdpa_proof_case(
        &runtime,
        72,
        &kept_rows,
        &query_ends,
        &complete_counts,
        [1.1, 2.2, 3.3],
    )
    .expect("qwen4 case builds");
    let nax_output = kernels
        .sparse_block_sdpa_prefill(&runtime, &qwen4_case.as_inputs(4))
        .expect("NAX dispatch succeeds");
    assert!(
        qwen4_case
            .verify_against_dense_with_tolerance(
                &runtime,
                nax_output,
                &kept_rows,
                &query_ends,
                4,
                2e-3,
            )
            .expect("NAX verification runs")
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_prove_prefill_indexer_nax_kernel_on_gpu() {
    let runtime = test_runtime();
    let kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    match prove_prefill_indexer_nax_kernel(&runtime, &kernels) {
        Ok(passed) => assert!(passed, "NAX prefill indexer must match float32 reference"),
        Err(error) if error.to_string().contains("Unable to load kernel") => {}
        Err(error) => panic!("unexpected NAX prefill indexer proof error: {error}"),
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_float32_reference_for_nax_prefill_indexer_tiles_and_edge_cases() {
    let runtime = test_runtime();
    let mut kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    match prove_prefill_indexer_nax_kernel(&runtime, &kernels) {
        Ok(true) => {}
        Ok(false) => panic!("NAX prefill indexer parity failed on M5 GPU"),
        Err(error) if error.to_string().contains("Unable to load kernel") => return,
        Err(error) => panic!("unexpected NAX prefill indexer proof error: {error}"),
    }
    kernels.set_nax_indexer_enabled(true);

    // Positive: D=64, B_CAP > B (over-allocated slab), odd Q=19, odd B=41.
    let queries_d64 =
        deterministic_proof_bf16(&runtime, &[1, 4, 19, 64], 0.23).expect("d64 queries");
    let keys_slab_d64 =
        deterministic_proof_bf16(&runtime, &[1, 1, 64, 64], 0.91).expect("d64 keys");
    let complete_values_d64: Vec<i32> = (0..19)
        .map(|row| if row < 5 { 0 } else { row * 2 })
        .collect();
    let complete_d64 = runtime
        .array_from_i32(&complete_values_d64, &[19])
        .expect("complete_d64");
    let inputs_d64 = PrefillIndexerBlockScoreInputs {
        queries: &queries_d64,
        block_keys: &keys_slab_d64,
        complete_counts: &complete_d64,
        block_count: 41,
        inverse_sqrt_head_dimension: (64.0_f32).sqrt().recip(),
    };
    let nax_d64 = kernels
        .indexer_block_scores_prefill_nax(&runtime, &inputs_d64)
        .expect("d64 launch")
        .expect("d64 accepted");
    let reference_d64 =
        reference_composed_indexer_scores(&runtime, &inputs_d64, "d64 indexer reference")
            .expect("d64 reference");
    runtime
        .evaluate_arrays(&[&nax_d64, &reference_d64])
        .expect("evaluate d64");
    assert!(
        float_arrays_agree(&nax_d64, &reference_d64, 1e-4).expect("agree d64"),
        "D=64 over-allocated slab with zero complete rows must match float32 reference"
    );

    // Boundary: smallest prefill query count (Q=9 > INDEXER_DIRECT_MAX_QUERY_ROWS) and B=1.
    let queries_min = deterministic_proof_bf16(&runtime, &[1, 4, 9, 128], 0.5).expect("min q");
    let keys_min = deterministic_proof_bf16(&runtime, &[1, 1, 1, 128], 0.8).expect("min k");
    let complete_min = runtime
        .array_from_i32(&[0, 1, 1, 0, 1, 1, 0, 1, 1], &[9])
        .expect("min complete");
    let inputs_min = PrefillIndexerBlockScoreInputs {
        queries: &queries_min,
        block_keys: &keys_min,
        complete_counts: &complete_min,
        block_count: 1,
        inverse_sqrt_head_dimension: (128.0_f32).sqrt().recip(),
    };
    let nax_min = kernels
        .indexer_block_scores_prefill_nax(&runtime, &inputs_min)
        .expect("min boundary launch")
        .expect("min boundary accepted");
    let reference_min =
        reference_composed_indexer_scores(&runtime, &inputs_min, "min boundary reference")
            .expect("min boundary reference");
    runtime
        .evaluate_arrays(&[&nax_min, &reference_min])
        .expect("evaluate min boundary");
    assert!(
        float_arrays_agree(&nax_min, &reference_min, 1e-4).expect("agree min boundary"),
        "Q=9, B=1 boundary must match float32 reference"
    );

    // Edge: all queries causally masked (`complete_counts = 0`) triggers full causal early-out.
    let queries_d128 =
        deterministic_proof_bf16(&runtime, &[1, 4, 33, 128], 1.5).expect("d128 queries");
    let keys_d128 = deterministic_proof_bf16(&runtime, &[1, 1, 65, 128], 2.2).expect("d128 keys");
    let all_zero_complete = runtime
        .array_from_i32(&[0; 33], &[33])
        .expect("zero complete");
    let inputs_all_masked = PrefillIndexerBlockScoreInputs {
        queries: &queries_d128,
        block_keys: &keys_d128,
        complete_counts: &all_zero_complete,
        block_count: 65,
        inverse_sqrt_head_dimension: (128.0_f32).sqrt().recip(),
    };
    let masked_all = kernels
        .indexer_block_scores_prefill_nax_with_tile(&runtime, &inputs_all_masked, (16, 32))
        .expect("all-masked launch")
        .expect("all-masked accepted");
    runtime
        .evaluate_arrays(&[&masked_all])
        .expect("evaluate all-masked");
    assert!(
        masked_all
            .to_vec_f32()
            .expect("read all-masked")
            .into_iter()
            .all(|score| score == f32::NEG_INFINITY),
        "all-zero complete_counts must emit -INFINITY everywhere"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_return_none_from_nax_prefill_indexer_when_disabled_or_unsupported() {
    let runtime = test_runtime();
    let mut kernels = SparseAttentionPrefillKernels::declare().expect("kernels declare");
    assert!(!kernels.is_nax_indexer_enabled());
    let queries = deterministic_proof_bf16(&runtime, &[1, 4, 16, 128], 0.3).expect("queries");
    let keys = deterministic_proof_bf16(&runtime, &[1, 1, 32, 128], 0.5).expect("keys");
    let complete_counts = runtime.array_from_i32(&[16; 16], &[16]).expect("complete");
    let inverse_sqrt_head_dimension = (128.0_f32).sqrt().recip();
    let valid_inputs = PrefillIndexerBlockScoreInputs {
        queries: &queries,
        block_keys: &keys,
        complete_counts: &complete_counts,
        block_count: 32,
        inverse_sqrt_head_dimension,
    };

    // Disabled by default -> returns Ok(None) and reports can_score false.
    assert!(!kernels.can_score_indexer_blocks_prefill_nax(&queries, &keys));
    assert!(
        kernels
            .indexer_block_scores_prefill_nax(&runtime, &valid_inputs)
            .expect("disabled returns Ok(None)")
            .is_none()
    );

    kernels.set_nax_indexer_enabled(true);
    assert!(kernels.can_score_indexer_blocks_prefill_nax(&queries, &keys));

    // Q <= 8 belongs to indexer_block_scores_direct -> returns Ok(None).
    let queries_small = deterministic_proof_bf16(&runtime, &[1, 4, 8, 128], 0.3).expect("small q");
    let complete_small = runtime
        .array_from_i32(&[8; 8], &[8])
        .expect("small complete");
    assert!(!kernels.can_score_indexer_blocks_prefill_nax(&queries_small, &keys));
    assert!(
        kernels
            .indexer_block_scores_prefill_nax(
                &runtime,
                &PrefillIndexerBlockScoreInputs {
                    queries: &queries_small,
                    block_keys: &keys,
                    complete_counts: &complete_small,
                    block_count: 32,
                    inverse_sqrt_head_dimension,
                },
            )
            .expect("small Q returns Ok(None)")
            .is_none()
    );

    // Unsupported head dimension (96) and unsupported tile (64, 64) -> Ok(None).
    let queries_unsupported_dim =
        deterministic_proof_bf16(&runtime, &[1, 4, 16, 96], 0.3).expect("unsupported q");
    let keys_unsupported_dim =
        deterministic_proof_bf16(&runtime, &[1, 1, 32, 96], 0.5).expect("unsupported k");
    assert!(
        !kernels
            .can_score_indexer_blocks_prefill_nax(&queries_unsupported_dim, &keys_unsupported_dim)
    );
    assert!(
        kernels
            .indexer_block_scores_prefill_nax_with_tile(&runtime, &valid_inputs, (64, 64))
            .expect("unsupported tile returns Ok(None)")
            .is_none()
    );

    // Float32 queries (non-bfloat16) and block_count > key_cap -> Ok(None).
    let queries_float32 = runtime
        .astype(&queries, MlxDtype::Float32)
        .expect("f32 queries");
    assert!(!kernels.can_score_indexer_blocks_prefill_nax(&queries_float32, &keys));
    assert!(
        kernels
            .indexer_block_scores_prefill_nax_with_tile(
                &runtime,
                &PrefillIndexerBlockScoreInputs {
                    block_count: 33,
                    ..valid_inputs
                },
                (DEFAULT_NAX_INDEXER_Q_TILE, DEFAULT_NAX_INDEXER_B_TILE),
            )
            .expect("oversized block_count returns Ok(None)")
            .is_none()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_exact_topk_across_non_multiple_of_four_and_register_streaming_boundaries() {
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return;
    }
    let runtime = test_runtime();
    let kernels = SparseAttentionPrefillKernels::declare().expect("prefill kernels");

    // Negative: invalid kept count or fewer blocks than kept must return Ok(None).
    let tiny_scores = runtime
        .array_from_f32(&[1.0, 2.0, 3.0], &[1, 1, 3])
        .expect("tiny scores");
    assert!(
        kernels
            .topk_block_indices(&runtime, &tiny_scores, 0)
            .expect("zero kept")
            .is_none()
    );
    assert!(
        kernels
            .topk_block_indices(&runtime, &tiny_scores, 4)
            .expect("kept > blocks")
            .is_none()
    );

    // Boundary: tiny non-multiple-of-4 (B=5), exact register-resident ceiling
    // (B=16,384), and first streaming non-multiple-of-4 block count (B=16,385).
    for (block_count, kept_count) in [
        (5_usize, 4_i32),
        (16_384_usize, 16_i32),
        (16_385_usize, 16_i32),
    ] {
        let mut score_values: Vec<f32> = (0..block_count)
            .map(|block_index| -10.0 + ((block_index * 7_919) % 1_009) as f32 * 1e-3)
            .collect();
        // Plant distinct strict winners including the final odd-tail index.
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
            .expect("scores");
        let kept = kernels
            .topk_block_indices(&runtime, &scores, kept_count)
            .expect("topk runs")
            .expect("topk accepted");
        let kept_i32 = runtime.astype(&kept, MlxDtype::Int32).expect("i32");
        runtime.evaluate_arrays(&[&kept_i32]).expect("eval");
        let actual: Vec<usize> = kept_i32
            .to_vec_i32()
            .expect("vec")
            .into_iter()
            .map(|value| value as usize)
            .collect();
        assert_eq!(
            actual, planted,
            "B={block_count} KEPT={kept_count} mismatch"
        );
    }
}
