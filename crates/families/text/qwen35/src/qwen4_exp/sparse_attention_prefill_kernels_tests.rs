use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    DEFAULT_NAX_PREFILL_Q_TILE, DEFAULT_NAX_PREFILL_TILE_KEYS, SparseAttentionPrefillKernels,
    select_fitting_heads_per_simd,
};
use crate::qwen4_exp::sparse_attention_kernels::{SparseAttentionKernels, SparseBlockSdpaInputs};
use crate::qwen4_exp::sparse_attention_proof::{
    build_qwen4_nax_sdpa_proof_case, build_sparse_sdpa_proof_case, prove_prefill_kernels,
    prove_prefill_sdpa_nax_schedule, prove_topk_block_indices_for_rows,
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
