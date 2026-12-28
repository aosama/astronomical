use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use crate::sparse_attention_branch_and_bound::bnb_test_support::{
    BnbParityCase, ZeroBnbFixture, bnb_test_runtime, bnb_test_runtime_and_kernels,
    build_periodic_tie_block_keys,
};
use crate::sparse_attention_branch_and_bound::{QsaBranchAndBoundInputs, u32_index_arrays_equal};
use crate::sparse_attention_kernels::SparseAttentionKernels;
use crate::sparse_attention_proof::{deterministic_proof_bf16, reference_composed_indexer_scores};

fn flat_metal3_topk(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    bnb_inputs: &QsaBranchAndBoundInputs<'_>,
) -> MlxArray {
    let scores = reference_composed_indexer_scores(
        runtime,
        &bnb_inputs.as_prefill_score_inputs(),
        "flat Metal 3 reference scores",
    )
    .unwrap();
    kernels
        .prefill
        .topk_block_indices(runtime, &scores, bnb_inputs.kept_block_count)
        .unwrap()
        .unwrap()
}

fn assert_prefill_bnb_matches_flat_on_both_tiers(
    prefill_case: &BnbParityCase<'_>,
    prefill_runtime: &MlxRuntime,
    prefill_kernels: &SparseAttentionKernels,
) {
    prefill_case.with_bnb_inputs(prefill_runtime, |bnb_inputs| {
        let block_count = prefill_case.block_count;
        let expected_metal3 = flat_metal3_topk(prefill_runtime, prefill_kernels, bnb_inputs);
        let actual_metal3 = prefill_kernels
            .prefill_branch_and_bound
            .select_topk_blocks_with_tier_unchecked(prefill_runtime, bnb_inputs, false)
            .expect("Metal 3 prefill B&B runs")
            .expect("Metal 3 prefill B&B accepts shape");
        assert!(
            u32_index_arrays_equal(prefill_runtime, &actual_metal3, &expected_metal3).unwrap(),
            "Metal 3 dual-ball prefill B&B must match flat QSA with 0 mismatches (Q={}, B={block_count})",
            prefill_case.queries.shape()[2]
        );

        if prefill_kernels.prefill.is_nax_indexer_enabled() {
            assert!(prefill_kernels.prefill_branch_and_bound.is_nax_scorer_enabled());
            let nax_scores = prefill_kernels
                .prefill
                .indexer_block_scores_prefill_nax(prefill_runtime, &bnb_inputs.as_prefill_score_inputs())
                .unwrap()
                .unwrap();
            let nax_kept = prefill_kernels
                .prefill
                .topk_block_indices(prefill_runtime, &nax_scores, prefill_case.kept_count)
                .unwrap()
                .unwrap();
            let served_pruned =
                if block_count > prefill_kernels.prefill_branch_and_bound.min_complete_blocks() {
                    prefill_kernels
                        .select_branch_and_bound_topk_blocks(prefill_runtime, bnb_inputs)
                        .expect("served prefill B&B runs")
                        .expect("served prefill B&B active past tier crossover")
                } else {
                    assert!(
                        prefill_kernels
                            .select_branch_and_bound_topk_blocks(prefill_runtime, bnb_inputs)
                            .expect("below NAX crossover declines cleanly")
                            .is_none()
                    );
                    prefill_kernels
                        .prefill_branch_and_bound
                        .select_topk_blocks_with_tier_unchecked(prefill_runtime, bnb_inputs, true)
                        .expect("direct NAX prefill B&B runs")
                        .expect("direct NAX prefill B&B accepts shape")
                };
            assert!(
                u32_index_arrays_equal(prefill_runtime, &served_pruned, &nax_kept).unwrap(),
                "NAX dual-ball prefill B&B must match flat NAX prefill QSA with 0 mismatches (Q={}, B={block_count})",
                prefill_case.queries.shape()[2]
            );
        }
    });
}

fn build_coherent_prefill_queries(
    runtime: &MlxRuntime,
    block_keys: &MlxArray,
    query_count: i32,
    block_count: i32,
) -> MlxArray {
    // Consecutive 32-query tiles share local semantic topic anchors plus small
    // rotary perturbations, mirroring Qwen 4 `partial_rotary_factor = 0.25`.
    let tiles = (query_count + 31) / 32;
    let total_ht = 4 * tiles;
    let mut anchor_ids = Vec::with_capacity(total_ht as usize);
    for ht in 0..total_ht {
        anchor_ids.push(((ht * 131 + 17) * 32) % block_count);
    }
    let idx = runtime.array_from_i32(&anchor_ids, &[total_ht]).unwrap();
    let gathered = runtime
        .astype(
            &runtime.take_axis(block_keys, &idx, 2).unwrap(),
            MlxDtype::Float32,
        )
        .unwrap();
    let tile_anchors = runtime.reshape(&gathered, &[1, 4, tiles, 1, 128]).unwrap();
    let expanded = runtime
        .reshape(
            &runtime
                .broadcast_to(&tile_anchors, &[1, 4, tiles, 32, 128])
                .unwrap(),
            &[1, 4, tiles * 32, 128],
        )
        .unwrap();
    let sliced = runtime
        .slice(
            &expanded,
            &[0, 0, 0, 0],
            &[1, 4, query_count, 128],
            &[1, 1, 1, 1],
        )
        .unwrap();
    let jitter = runtime
        .astype(
            &deterministic_proof_bf16(runtime, &[1, 4, query_count, 128], 0.91).unwrap(),
            MlxDtype::Float32,
        )
        .unwrap();
    let combined = runtime
        .add(&sliced, &runtime.multiply_scalar(&jitter, 0.08).unwrap())
        .unwrap();
    runtime.astype(&combined, MlxDtype::BFloat16).unwrap()
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_flat_prefill_qsa_topk_bit_exact_across_64k_128k_and_256k_prefill_chunks() {
    let (runtime, kernels) = bnb_test_runtime_and_kernels(3, 512);
    assert!(kernels.prefill_branch_and_bound.is_enabled());

    // Cover `Q in {64, 512, 2048}` across `64K+` (`16,423` blocks with partial tail),
    // `128K+` (`32,775` blocks), and `256K` (`65,536` blocks), including causal-straddling
    // per-query `complete_counts` across 4-token compression boundaries.
    for (query_count, block_count) in [
        (64_i32, 16_423_i32),
        (512_i32, 32_775_i32),
        (2_048_i32, 16_423_i32),
        (64_i32, 65_536_i32),
    ] {
        let block_keys =
            deterministic_proof_bf16(&runtime, &[1, 1, block_count, 128], 1.13).unwrap();
        let queries =
            build_coherent_prefill_queries(&runtime, &block_keys, query_count, block_count);
        let first_complete = block_count - (query_count / 4) - 2;
        let comp_host: Vec<i32> = (0..query_count)
            .map(|q| (first_complete + (q + 1) / 4).min(block_count))
            .collect();
        let complete_counts = runtime.array_from_i32(&comp_host, &[query_count]).unwrap();
        assert_prefill_bnb_matches_flat_on_both_tiers(
            &BnbParityCase::new(&queries, &block_keys, &complete_counts, block_count, 512),
            &runtime,
            &kernels,
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_flat_prefill_qsa_topk_bit_exact_on_tied_scores_and_unaligned_tiles() {
    let (runtime, kernels) = bnb_test_runtime_and_kernels(3, 512);

    // 199 blocks (6 full super-blocks + 7 tail blocks) with a periodic 23-block
    // pattern so cutoff scores tie repeatedly across super-blocks, tested on an
    // unaligned `Q = 69` prefill chunk (4 full 16-query tiles + 1 partial 5-query tile).
    let (query_count, block_count, kept_count) = (69_i32, 199_i32, 16_i32);
    let block_keys = build_periodic_tie_block_keys(&runtime, block_count, 23, (17, 0.11));
    let queries = deterministic_proof_bf16(&runtime, &[1, 4, query_count, 128], 1.25).unwrap();
    let comp_host: Vec<i32> = (0..query_count)
        .map(|q| 130 + ((q * 69) / query_count))
        .collect();
    let complete_counts = runtime.array_from_i32(&comp_host, &[query_count]).unwrap();
    let tie_case = BnbParityCase::new(
        &queries,
        &block_keys,
        &complete_counts,
        block_count,
        kept_count,
    );
    let (centroids, radii) = tie_case.pyramid(&runtime);
    let bnb_inputs = tie_case.as_bnb_inputs((&centroids, &radii));
    let expected = flat_metal3_topk(&runtime, &kernels, &bnb_inputs);
    let actual = kernels
        .prefill_branch_and_bound
        .select_topk_blocks_with_tier_unchecked(&runtime, &bnb_inputs, false)
        .unwrap()
        .unwrap();
    assert!(u32_index_arrays_equal(&runtime, &actual, &expected).unwrap());

    // Partial pyramid (`avail_superblocks = 2 < 6` full super-blocks) must also
    // stay bit-exact by treating unindexed trailing super-blocks as unprunable.
    let partial_centroids = runtime
        .slice(&centroids, &[0, 0, 0, 0], &[1, 1, 2, 128], &[1, 1, 1, 1])
        .unwrap();
    let partial_radii = runtime
        .slice(&radii, &[0, 0, 0, 0], &[1, 1, 2, 1], &[1, 1, 1, 1])
        .unwrap();
    let partial_inputs = tie_case.as_bnb_inputs((&partial_centroids, &partial_radii));
    let partial_actual = kernels
        .prefill_branch_and_bound
        .select_topk_blocks_with_tier_unchecked(&runtime, &partial_inputs, false)
        .unwrap()
        .unwrap();
    assert!(u32_index_arrays_equal(&runtime, &partial_actual, &expected).unwrap());
}

#[test]
#[file_serial]
fn should_decline_prefill_bnb_cleanly_when_disabled_below_crossover_or_small_q() {
    let runtime = bnb_test_runtime(3, 512);
    let mut prefill_kernels = SparseAttentionKernels::declare().expect("kernels declare");
    let wide_fixture = ZeroBnbFixture::new(&runtime, 32);

    assert!(
        prefill_kernels
            .prefill_branch_and_bound
            .select_topk_blocks(&runtime, &wide_fixture.inputs(16))
            .unwrap()
            .is_none()
    );
    prefill_kernels.prefill_branch_and_bound.set_enabled(true);

    assert!(
        prefill_kernels
            .prefill_branch_and_bound
            .select_topk_blocks_above_crossover(&runtime, &wide_fixture.inputs(16))
            .unwrap()
            .is_none()
    );

    let narrow_fixture = ZeroBnbFixture::new(&runtime, 8);
    assert!(
        prefill_kernels
            .prefill_branch_and_bound
            .select_topk_blocks(&runtime, &narrow_fixture.inputs(16))
            .unwrap()
            .is_none()
    );

    let prefill_snap = prefill_kernels
        .prefill_branch_and_bound
        .telemetry_snapshot();
    assert_eq!(prefill_snap.disabled_skips, 1);
    assert_eq!(prefill_snap.below_crossover_skips, 1);
    assert_eq!(prefill_snap.unsupported_shape_fallbacks, 1);
    assert_eq!(prefill_snap.served_calls, 0);
}
