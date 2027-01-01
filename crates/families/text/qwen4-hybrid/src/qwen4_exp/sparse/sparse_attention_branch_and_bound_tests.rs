use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::bnb_test_support::{
    BnbParityCase, ZeroBnbFixture, bnb_test_runtime, bnb_test_runtime_and_kernels,
    build_periodic_tie_block_keys,
};
use super::{QsaBranchAndBoundInputs, build_superblock_pyramid_for_prefix, u32_index_arrays_equal};
use crate::qwen4_exp::growing_sequence::GrowingSequence;
use crate::qwen4_exp::request_state::IndexerLayerState;
use crate::qwen4_exp::sparse_attention_kernels::SparseAttentionKernels;
use crate::qwen4_exp::sparse_attention_proof::deterministic_proof_bf16;
use crate::qwen4_exp::sparse_attention_superblocks::{
    compute_superblock_centroids_and_radii, sync_indexer_superblock_pyramid,
};

fn assert_branch_and_bound_matches_flat_bit_exact(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    case: &BnbParityCase<'_>,
) {
    case.with_bnb_inputs(runtime, |bnb_inputs| {
        let flat_scores = kernels
            .indexer_block_scores_direct(
                runtime,
                case.queries,
                case.block_keys,
                case.complete_counts,
                case.block_count,
                bnb_inputs.inverse_sqrt_head_dimension,
            )
            .expect("flat direct scorer launches")
            .expect("flat direct scorer accepts shape");
        let flat_kept = kernels
            .prefill
            .topk_block_indices(runtime, &flat_scores, case.kept_count)
            .expect("flat radix topk launches")
            .expect("flat radix topk accepts shape");
        let pruned_kept = kernels
            .branch_and_bound
            .select_topk_blocks(runtime, bnb_inputs)
            .expect("branch-and-bound launches")
            .expect("branch-and-bound accepts shape");
        assert!(
            u32_index_arrays_equal(runtime, &pruned_kept, &flat_kept).unwrap(),
            "branch-and-bound QSA must match flat QSA with 0 index mismatches"
        );
    });
}

fn assert_past_crossover_decode_and_verify_parity(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) {
    assert!(kernels.branch_and_bound.is_enabled());
    // 16,423 blocks (> 16,384 crossover = 65,692 tokens): 513 full 32-block
    // super-blocks plus a 7-block partial tail super-block across Q=1 decode and Q=8 verify.
    let block_count = 16_423_i32;
    let block_keys =
        deterministic_proof_bf16(runtime, &[1, 1, block_count, 128], 1.15).expect("block keys");
    for query_count in [1_i32, 8_i32] {
        let queries = deterministic_proof_bf16(
            runtime,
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
            runtime,
            kernels,
            &BnbParityCase::new(&queries, &block_keys, &complete_counts, block_count, 512),
        );
    }
}

fn assert_tie_break_and_pyramid_rewind(runtime: &MlxRuntime, kernels: &SparseAttentionKernels) {
    let block_count = 99_i32;
    let block_keys = build_periodic_tie_block_keys(runtime, block_count, 17, (19, 0.13));
    let queries = deterministic_proof_bf16(runtime, &[1, 4, 2, 128], 1.4).unwrap();
    let complete_counts = runtime.array_from_i32(&[96, 99], &[2]).unwrap();
    assert_branch_and_bound_matches_flat_bit_exact(
        runtime,
        kernels,
        &BnbParityCase::new(&queries, &block_keys, &complete_counts, block_count, 16),
    );

    let block_seq = GrowingSequence::starting_with(runtime, &block_keys, 2).unwrap();
    let tail_keys = runtime.zeros(&[1, 4, 128], MlxDtype::BFloat16).unwrap();
    let mut state =
        IndexerLayerState::with_synced_superblocks(runtime, block_seq, tail_keys, 0, 396).unwrap();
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
    let extra_block = deterministic_proof_bf16(runtime, &[1, 1, 2, 128], 3.1).unwrap();
    state.block_keys.append(runtime, &extra_block).unwrap();
    sync_indexer_superblock_pyramid(runtime, &mut state).unwrap();
    assert_eq!(
        state
            .superblock_pyramid
            .as_ref()
            .unwrap()
            .used_superblocks(),
        2
    );
}

fn assert_bnb_precondition_refusals(runtime: &MlxRuntime) {
    let mut kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let fixture = ZeroBnbFixture::new(runtime, 2);

    assert!(
        kernels
            .branch_and_bound
            .select_topk_blocks(runtime, &fixture.inputs(16))
            .unwrap()
            .is_none()
    );
    kernels.branch_and_bound.set_enabled(true);
    assert!(
        kernels
            .branch_and_bound
            .select_topk_blocks(runtime, &fixture.inputs(7))
            .unwrap()
            .is_none()
    );
    let wide_fixture = ZeroBnbFixture::new(runtime, 9);
    assert!(
        kernels
            .branch_and_bound
            .select_topk_blocks(runtime, &wide_fixture.inputs(16))
            .unwrap()
            .is_none()
    );
    assert!(
        kernels
            .branch_and_bound
            .select_topk_blocks_above_crossover(runtime, &fixture.inputs(16))
            .unwrap()
            .is_none()
    );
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

fn assert_partial_pyramid_and_tg_fallbacks(runtime: &MlxRuntime, kernels: &SparseAttentionKernels) {
    assert!(matches!(
        kernels.branch_and_bound.indirect_topk_threads(),
        256 | 512 | 1024
    ));
    let block_count = 99_i32;
    let queries = deterministic_proof_bf16(runtime, &[1, 4, 2, 128], 1.4).unwrap();
    let block_keys = deterministic_proof_bf16(runtime, &[1, 1, block_count, 128], 0.9).unwrap();
    let complete_counts = runtime.array_from_i32(&[96, 99], &[2]).unwrap();
    let partial_slice = runtime
        .slice(&block_keys, &[0, 0, 0, 0], &[1, 1, 32, 128], &[1, 1, 1, 1])
        .unwrap();
    let (centroids, radii) =
        compute_superblock_centroids_and_radii(runtime, &partial_slice, 1, 128).unwrap();
    let flat_indices = flat_qsa_topk_indices_i32(
        runtime,
        kernels,
        &queries,
        &block_keys,
        &complete_counts,
        block_count,
        16,
    );
    let pruned_kept = kernels
        .branch_and_bound
        .select_topk_blocks(
            runtime,
            &QsaBranchAndBoundInputs::from_pyramid(
                (&queries, &block_keys, &complete_counts),
                (&centroids, &radii),
                (block_count, 16, (128.0_f32).sqrt().recip()),
            ),
        )
        .unwrap()
        .unwrap();
    let pruned_i32 = runtime.astype(&pruned_kept, MlxDtype::Int32).unwrap();
    runtime.evaluate_arrays(&[&pruned_i32]).unwrap();
    assert_eq!(pruned_i32.to_vec_i32().unwrap(), flat_indices);

    let tg_blocks = 135_i32;
    let tg_queries = deterministic_proof_bf16(runtime, &[1, 4, 3, 128], 0.6).unwrap();
    let tg_keys = deterministic_proof_bf16(runtime, &[1, 1, tg_blocks, 128], 1.7).unwrap();
    let tg_counts = runtime.array_from_i32(&[129, 132, 135], &[3]).unwrap();
    let (tg_centroids, tg_radii) =
        build_superblock_pyramid_for_prefix(runtime, &tg_keys, tg_blocks).unwrap();
    let tg_flat = flat_qsa_topk_indices_i32(
        runtime,
        kernels,
        &tg_queries,
        &tg_keys,
        &tg_counts,
        tg_blocks,
        16,
    );
    let tg_inputs = QsaBranchAndBoundInputs::from_pyramid(
        (&tg_queries, &tg_keys, &tg_counts),
        (&tg_centroids, &tg_radii),
        (tg_blocks, 16, (128.0_f32).sqrt().recip()),
    );
    for tg in [512_i32, 256_i32] {
        let tg_kept = kernels
            .branch_and_bound
            .select_topk_blocks_with_threads(runtime, &tg_inputs, tg)
            .unwrap()
            .unwrap();
        let tg_i32 = runtime.astype(&tg_kept, MlxDtype::Int32).unwrap();
        runtime.evaluate_arrays(&[&tg_i32]).unwrap();
        assert_eq!(tg_i32.to_vec_i32().unwrap(), tg_flat, "TG={tg}");
    }
}

#[test]
#[file_serial]
fn should_match_flat_qsa_topk_across_crossover_ties_partial_pyramids_fallbacks_and_refusals() {
    let runtime = bnb_test_runtime(2, 256);
    assert_bnb_precondition_refusals(&runtime);
    if !cfg!(target_os = "macos") {
        return;
    }
    let (_, kernels) = bnb_test_runtime_and_kernels(2, 256);
    assert_past_crossover_decode_and_verify_parity(&runtime, &kernels);
    assert_tie_break_and_pyramid_rewind(&runtime, &kernels);
    assert_partial_pyramid_and_tg_fallbacks(&runtime, &kernels);
}
