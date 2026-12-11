use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{SparseAttentionPrefillKernels, select_fitting_heads_per_simd};
use crate::qwen4_exp::sparse_attention_kernels::{SparseAttentionKernels, SparseBlockSdpaInputs};
use crate::qwen4_exp::sparse_attention_proof::{
    build_sparse_sdpa_proof_case, prove_prefill_kernels, prove_topk_block_indices_for_rows,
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
    // Uneven register-cached row (`4093 <= 16384`), wide prefill row (`Q = 5`, TG = 256),
    // and streaming row (`16500 > 16384`, bypassing register cache at `Q = 1`, TG = 1024).
    for (query_count, block_count, kept_count) in
        [(1, 4_093, 512), (5, 4_093, 512), (1, 16_500, 512)]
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
}
