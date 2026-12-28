use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::QsaBranchAndBoundInputs;
use crate::growing_sequence::GrowingSequence;
use crate::request_state::IndexerLayerState;
use crate::sparse_attention_kernels::SparseAttentionKernels;
use crate::sparse_attention_proof::{deterministic_proof_bf16, proven_sparse_attention_kernels};
use crate::sparse_attention_superblocks::{
    QSA_SUPERBLOCK_BLOCKS, compute_superblock_centroids_and_radii, sync_indexer_superblock_pyramid,
};

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

fn build_pyramid_views(
    runtime: &MlxRuntime,
    block_keys: &MlxArray,
    block_count: i32,
) -> (MlxArray, MlxArray) {
    let full_superblocks = block_count / QSA_SUPERBLOCK_BLOCKS;
    let complete_prefix = runtime
        .slice(
            block_keys,
            &[0, 0, 0, 0],
            &[1, 1, full_superblocks * QSA_SUPERBLOCK_BLOCKS, 128],
            &[1, 1, 1, 1],
        )
        .expect("complete superblock prefix slices");
    compute_superblock_centroids_and_radii(runtime, &complete_prefix, full_superblocks, 128)
        .expect("centroids and radii compute")
}

fn assert_branch_and_bound_matches_flat_bit_exact(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    queries: &MlxArray,
    block_keys: &MlxArray,
    complete_counts: &MlxArray,
    block_count: i32,
    kept_count: i32,
) {
    let inv_sqrt_d = (128.0_f32).sqrt().recip();
    let (centroids, radii) = build_pyramid_views(runtime, block_keys, block_count);
    let flat_scores = kernels
        .indexer_block_scores_direct(
            runtime,
            queries,
            block_keys,
            complete_counts,
            block_count,
            inv_sqrt_d,
        )
        .expect("flat direct scorer launches")
        .expect("flat direct scorer accepts shape");
    let flat_kept = kernels
        .prefill
        .topk_block_indices(runtime, &flat_scores, kept_count)
        .expect("flat radix topk launches")
        .expect("flat radix topk accepts shape");
    let pruned_kept = kernels
        .branch_and_bound
        .select_topk_blocks(
            runtime,
            &QsaBranchAndBoundInputs {
                queries,
                block_keys,
                superblock_centroids: &centroids,
                superblock_radii: &radii,
                complete_counts,
                block_count,
                kept_block_count: kept_count,
                inverse_sqrt_head_dimension: inv_sqrt_d,
            },
        )
        .expect("branch-and-bound launches")
        .expect("branch-and-bound accepts shape");
    let flat_i32 = runtime.astype(&flat_kept, MlxDtype::Int32).unwrap();
    let pruned_i32 = runtime.astype(&pruned_kept, MlxDtype::Int32).unwrap();
    runtime.evaluate_arrays(&[&flat_i32, &pruned_i32]).unwrap();
    let flat_indices = flat_i32.to_vec_i32().unwrap();
    let pruned_indices = pruned_i32.to_vec_i32().unwrap();
    assert_eq!(
        pruned_indices, flat_indices,
        "branch-and-bound QSA must match flat QSA with 0 index mismatches"
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_flat_qsa_topk_indices_bit_exact_across_decode_and_eight_row_verify_past_crossover()
{
    let runtime = test_runtime();
    let kernels = proven_sparse_attention_kernels(&runtime)
        .expect("startup proof runs")
        .expect("sparse attention kernels enabled");
    assert!(kernels.branch_and_bound.is_enabled());

    // 16,423 blocks (> 16,384 crossover = 65,692 tokens): 513 full 32-block
    // super-blocks plus a 7-block partial tail super-block.
    let block_count = 16_423_i32;
    let block_keys =
        deterministic_proof_bf16(&runtime, &[1, 1, block_count, 128], 1.15).expect("block keys");
    for query_count in [1_i32, 4_i32, 8_i32] {
        let queries = deterministic_proof_bf16(
            &runtime,
            &[1, 4, query_count, 128],
            0.35 + query_count as f32,
        )
        .expect("queries");
        let complete_host: Vec<i32> = (0..query_count)
            .map(|row_index| block_count - query_count + 1 + row_index)
            .collect();
        let complete_counts = runtime
            .array_from_i32(&complete_host, &[query_count])
            .expect("complete_counts");
        assert_branch_and_bound_matches_flat_bit_exact(
            &runtime,
            &kernels,
            &queries,
            &block_keys,
            &complete_counts,
            block_count,
            512,
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_flat_qsa_topk_indices_bit_exact_at_128k_token_scale() {
    let runtime = test_runtime();
    let kernels = proven_sparse_attention_kernels(&runtime)
        .expect("startup proof runs")
        .expect("sparse attention kernels enabled");
    // 32,775 blocks = 131,100 tokens (> 128K context) with an 8-row DFlash2 window.
    let (query_count, block_count) = (8_i32, 32_775_i32);
    let queries =
        deterministic_proof_bf16(&runtime, &[1, 4, query_count, 128], 2.05).expect("queries");
    let block_keys =
        deterministic_proof_bf16(&runtime, &[1, 1, block_count, 128], 0.77).expect("block keys");
    let complete_host: Vec<i32> = (0..query_count)
        .map(|row_index| 32_768 + row_index)
        .collect();
    let complete_counts = runtime
        .array_from_i32(&complete_host, &[query_count])
        .expect("complete_counts");
    assert_branch_and_bound_matches_flat_bit_exact(
        &runtime,
        &kernels,
        &queries,
        &block_keys,
        &complete_counts,
        block_count,
        512,
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_break_ties_toward_smaller_block_indices_and_truncate_pyramid_on_rewind() {
    let runtime = test_runtime();
    let kernels = proven_sparse_attention_kernels(&runtime)
        .expect("startup proof runs")
        .expect("sparse attention kernels enabled");

    // Repeat an identical 17-block pattern across 99 blocks (3 full super-blocks + 3 tail blocks)
    // so cutoff scores tie across distant super-blocks and inside the partial tail.
    let block_count = 99_i32;
    let pattern_rows = 17_usize;
    let mut raw_keys = Vec::with_capacity(block_count as usize * 128);
    for block_index in 0..block_count as usize {
        let pattern_id = block_index % pattern_rows;
        for dim_index in 0..128_usize {
            raw_keys.push(((pattern_id * 19 + dim_index) as f32 * 0.13).cos() * 0.5);
        }
    }
    let block_keys = runtime
        .astype(
            &runtime
                .array_from_f32(&raw_keys, &[1, 1, block_count, 128])
                .unwrap(),
            MlxDtype::BFloat16,
        )
        .unwrap();
    let queries = deterministic_proof_bf16(&runtime, &[1, 4, 2, 128], 1.4).unwrap();
    let complete_counts = runtime.array_from_i32(&[96, 99], &[2]).unwrap();
    assert_branch_and_bound_matches_flat_bit_exact(
        &runtime,
        &kernels,
        &queries,
        &block_keys,
        &complete_counts,
        block_count,
        16,
    );

    // Verify incremental super-block growth and rewind truncation across 32-block boundaries.
    let block_seq = GrowingSequence::starting_with(&runtime, &block_keys, 2).unwrap();
    let tail_keys = runtime.zeros(&[1, 4, 128], MlxDtype::BFloat16).unwrap();
    let mut state =
        IndexerLayerState::with_synced_superblocks(&runtime, block_seq, tail_keys, 0, 396).unwrap();
    assert_eq!(
        state
            .superblock_pyramid
            .as_ref()
            .unwrap()
            .used_superblocks(),
        3
    );
    state.truncate_to_complete_blocks(63);
    assert_eq!(state.block_keys.used_rows(), 63);
    assert_eq!(
        state
            .superblock_pyramid
            .as_ref()
            .unwrap()
            .used_superblocks(),
        1
    );
    let extra_block = deterministic_proof_bf16(&runtime, &[1, 1, 2, 128], 3.1).unwrap();
    state.block_keys.append(&runtime, &extra_block).unwrap();
    sync_indexer_superblock_pyramid(&runtime, &mut state).unwrap();
    assert_eq!(
        state
            .superblock_pyramid
            .as_ref()
            .unwrap()
            .used_superblocks(),
        2
    );
}

#[test]
#[file_serial]
fn should_return_none_when_branch_and_bound_preconditions_fail() {
    let runtime = test_runtime();
    let mut kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let valid_queries = runtime.zeros(&[1, 4, 2, 128], MlxDtype::BFloat16).unwrap();
    let valid_keys = runtime.zeros(&[1, 1, 64, 128], MlxDtype::BFloat16).unwrap();
    let valid_centroids = runtime.zeros(&[1, 1, 2, 128], MlxDtype::Float32).unwrap();
    let valid_radii = runtime.zeros(&[1, 1, 2, 1], MlxDtype::Float32).unwrap();
    let valid_counts = runtime.array_from_i32(&[64, 64], &[2]).unwrap();

    // Disabled before startup proof -> returns Ok(None).
    let disabled_attempt = kernels
        .branch_and_bound
        .select_topk_blocks(
            &runtime,
            &QsaBranchAndBoundInputs {
                queries: &valid_queries,
                block_keys: &valid_keys,
                superblock_centroids: &valid_centroids,
                superblock_radii: &valid_radii,
                complete_counts: &valid_counts,
                block_count: 64,
                kept_block_count: 16,
                inverse_sqrt_head_dimension: 0.08838835,
            },
        )
        .unwrap();
    assert!(disabled_attempt.is_none());

    kernels.branch_and_bound.set_enabled(true);

    // Unsupported kept_block_count (7) or block_count <= kept_block_count -> Ok(None).
    let bad_kept = kernels
        .branch_and_bound
        .select_topk_blocks(
            &runtime,
            &QsaBranchAndBoundInputs {
                queries: &valid_queries,
                block_keys: &valid_keys,
                superblock_centroids: &valid_centroids,
                superblock_radii: &valid_radii,
                complete_counts: &valid_counts,
                block_count: 64,
                kept_block_count: 7,
                inverse_sqrt_head_dimension: 0.08838835,
            },
        )
        .unwrap();
    assert!(bad_kept.is_none());

    // Wrong query count (Q = 9 > 8) -> Ok(None).
    let wide_queries = runtime.zeros(&[1, 4, 9, 128], MlxDtype::BFloat16).unwrap();
    let wide_counts = runtime.array_from_i32(&[64; 9], &[9]).unwrap();
    let rejected_wide = kernels
        .branch_and_bound
        .select_topk_blocks(
            &runtime,
            &QsaBranchAndBoundInputs {
                queries: &wide_queries,
                block_keys: &valid_keys,
                superblock_centroids: &valid_centroids,
                superblock_radii: &valid_radii,
                complete_counts: &wide_counts,
                block_count: 64,
                kept_block_count: 16,
                inverse_sqrt_head_dimension: 0.08838835,
            },
        )
        .unwrap();
    assert!(rejected_wide.is_none());

    // Below-crossover skip (`block_count <= 16,384`) increments `below_crossover_skips`.
    let below_crossover = kernels
        .branch_and_bound
        .select_topk_blocks_above_crossover(
            &runtime,
            &QsaBranchAndBoundInputs {
                queries: &valid_queries,
                block_keys: &valid_keys,
                superblock_centroids: &valid_centroids,
                superblock_radii: &valid_radii,
                complete_counts: &valid_counts,
                block_count: 64,
                kept_block_count: 16,
                inverse_sqrt_head_dimension: 0.08838835,
            },
        )
        .unwrap();
    assert!(below_crossover.is_none());

    let snapshot = kernels.branch_and_bound.telemetry_snapshot();
    assert_eq!(snapshot.disabled_skips, 1);
    assert_eq!(snapshot.unsupported_shape_fallbacks, 2);
    assert_eq!(snapshot.below_crossover_skips, 1);
    assert_eq!(snapshot.served_calls, 0);
}

fn flat_qsa_topk_indices_i32(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    queries: &MlxArray,
    block_keys: &MlxArray,
    complete_counts: &MlxArray,
    block_count: i32,
    kept_count: i32,
) -> Vec<i32> {
    let inv_sqrt_d = (128.0_f32).sqrt().recip();
    let flat_scores = kernels
        .indexer_block_scores_direct(
            runtime,
            queries,
            block_keys,
            complete_counts,
            block_count,
            inv_sqrt_d,
        )
        .expect("flat direct scorer launches")
        .expect("flat direct scorer accepts shape");
    let flat_kept = kernels
        .prefill
        .topk_block_indices(runtime, &flat_scores, kept_count)
        .expect("flat radix topk launches")
        .expect("flat radix topk accepts shape");
    let flat_i32 = runtime.astype(&flat_kept, MlxDtype::Int32).unwrap();
    runtime.evaluate_arrays(&[&flat_i32]).unwrap();
    flat_i32.to_vec_i32().unwrap()
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_flat_qsa_when_superblock_pyramid_is_partial() {
    let runtime = test_runtime();
    let kernels = proven_sparse_attention_kernels(&runtime)
        .expect("startup proof runs")
        .expect("sparse attention kernels enabled");
    assert!(matches!(
        kernels.branch_and_bound.indirect_topk_threads(),
        256 | 512 | 1024
    ));
    let block_count = 99_i32;
    let queries = deterministic_proof_bf16(&runtime, &[1, 4, 2, 128], 1.4).unwrap();
    let block_keys = deterministic_proof_bf16(&runtime, &[1, 1, block_count, 128], 0.9).unwrap();
    let complete_counts = runtime.array_from_i32(&[96, 99], &[2]).unwrap();
    let partial_slice = runtime
        .slice(&block_keys, &[0, 0, 0, 0], &[1, 1, 32, 128], &[1, 1, 1, 1])
        .unwrap();
    let (centroids, radii) =
        compute_superblock_centroids_and_radii(&runtime, &partial_slice, 1, 128).unwrap();
    let flat_indices = flat_qsa_topk_indices_i32(
        &runtime,
        &kernels,
        &queries,
        &block_keys,
        &complete_counts,
        block_count,
        16,
    );
    let pruned_kept = kernels
        .branch_and_bound
        .select_topk_blocks(
            &runtime,
            &QsaBranchAndBoundInputs {
                queries: &queries,
                block_keys: &block_keys,
                superblock_centroids: &centroids,
                superblock_radii: &radii,
                complete_counts: &complete_counts,
                block_count,
                kept_block_count: 16,
                inverse_sqrt_head_dimension: (128.0_f32).sqrt().recip(),
            },
        )
        .unwrap()
        .unwrap();
    let pruned_i32 = runtime.astype(&pruned_kept, MlxDtype::Int32).unwrap();
    runtime.evaluate_arrays(&[&pruned_i32]).unwrap();
    assert_eq!(pruned_i32.to_vec_i32().unwrap(), flat_indices);
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_flat_qsa_across_512_and_256_indirect_topk_threadgroup_fallbacks() {
    let runtime = test_runtime();
    let kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let chosen_tg = super::prove_qsa_branch_and_bound_kernels(&runtime, &kernels)
        .expect("branch-and-bound startup proof must not error")
        .expect("branch-and-bound startup proof must accept at least one TG size");
    assert!(matches!(chosen_tg, 256 | 512 | 1024));

    let block_count = 135_i32;
    let queries = deterministic_proof_bf16(&runtime, &[1, 4, 3, 128], 0.6).unwrap();
    let block_keys = deterministic_proof_bf16(&runtime, &[1, 1, block_count, 128], 1.7).unwrap();
    let complete_counts = runtime.array_from_i32(&[129, 132, 135], &[3]).unwrap();
    let (centroids, radii) = build_pyramid_views(&runtime, &block_keys, block_count);
    let flat_indices = flat_qsa_topk_indices_i32(
        &runtime,
        &kernels,
        &queries,
        &block_keys,
        &complete_counts,
        block_count,
        16,
    );
    let bnb_inputs = QsaBranchAndBoundInputs {
        queries: &queries,
        block_keys: &block_keys,
        superblock_centroids: &centroids,
        superblock_radii: &radii,
        complete_counts: &complete_counts,
        block_count,
        kept_block_count: 16,
        inverse_sqrt_head_dimension: (128.0_f32).sqrt().recip(),
    };
    for tg in [512_i32, 256_i32] {
        let pruned_kept = kernels
            .branch_and_bound
            .select_topk_blocks_with_threads(&runtime, &bnb_inputs, tg)
            .unwrap()
            .unwrap();
        let pruned_i32 = runtime.astype(&pruned_kept, MlxDtype::Int32).unwrap();
        runtime.evaluate_arrays(&[&pruned_i32]).unwrap();
        assert_eq!(pruned_i32.to_vec_i32().unwrap(), flat_indices, "TG={tg}");
    }
}
