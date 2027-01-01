//! Startup GPU capability parity proofs for dual-ball QSA prefill branch-and-bound
//! (`sparse_attention_prefill_bnb`, issue #3589).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen4_exp::sparse_attention_branch_and_bound::{
    INDIRECT_TOPK_THREADGROUP_CANDIDATES, QsaBranchAndBoundInputs,
    build_superblock_pyramid_for_prefix, u32_index_arrays_equal,
};
use crate::qwen4_exp::sparse_attention_kernels::SparseAttentionKernels;
use crate::qwen4_exp::sparse_attention_proof::{
    deterministic_proof_bf16, reference_composed_indexer_scores,
};

/// Startup GPU capability proof verifying dual-ball prefill branch-and-bound
/// (`Q = 37` = 2 full 16-row tiles + 1 partial 5-row tile, `B = 135`, `KEPT = 16`)
/// against flat QSA on both Metal 3 and (when supported) Metal 4 NAX tiers.
pub(in crate::qwen4_exp::sparse) fn prove_qsa_prefill_branch_and_bound_kernels(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<(bool, bool), MlxRuntimeError> {
    let (query_count, block_count, kept_count) = (37_i32, 135_i32, 16_i32);
    let queries = deterministic_proof_bf16(runtime, &[1, 4, query_count, 128], 0.55)?;
    let block_keys = deterministic_proof_bf16(runtime, &[1, 1, block_count, 128], 1.65)?;
    let (centroids, radii) =
        build_superblock_pyramid_for_prefix(runtime, &block_keys, block_count)?;
    let comp_host: Vec<i32> = (0..query_count)
        .map(|row| 98 + ((row * 37) / query_count))
        .collect();
    let complete_counts = runtime.array_from_i32(&comp_host, &[query_count])?;
    let inv_sqrt_d = (128.0_f32).sqrt().recip();
    let bnb_inputs = QsaBranchAndBoundInputs::from_pyramid(
        (&queries, &block_keys, &complete_counts),
        (&centroids, &radii),
        (block_count, kept_count, inv_sqrt_d),
    );

    if !prove_metal3_prefill_bnb_tier(runtime, kernels, &bnb_inputs)? {
        return Ok((false, false));
    }
    let nax_ok = if kernels.prefill.is_nax_indexer_enabled() {
        prove_nax_prefill_bnb_tier(runtime, kernels, &bnb_inputs).unwrap_or(false)
    } else {
        false
    };
    Ok((true, nax_ok))
}

fn prove_metal3_prefill_bnb_tier(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    inputs: &QsaBranchAndBoundInputs<'_>,
) -> Result<bool, MlxRuntimeError> {
    let flat_scores = reference_composed_indexer_scores(
        runtime,
        &inputs.as_prefill_score_inputs(),
        "prove Metal 3 prefill branch-and-bound",
    )?;
    verify_prefill_bnb_scores_against_tier(runtime, kernels, inputs, &flat_scores, false)
}

fn prove_nax_prefill_bnb_tier(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    inputs: &QsaBranchAndBoundInputs<'_>,
) -> Result<bool, MlxRuntimeError> {
    let Some(flat_scores) = kernels
        .prefill
        .indexer_block_scores_prefill_nax(runtime, &inputs.as_prefill_score_inputs())?
    else {
        return Ok(false);
    };
    verify_prefill_bnb_scores_against_tier(runtime, kernels, inputs, &flat_scores, true)
}

fn verify_prefill_bnb_scores_against_tier(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    inputs: &QsaBranchAndBoundInputs<'_>,
    flat_scores: &MlxArray,
    use_nax_tier: bool,
) -> Result<bool, MlxRuntimeError> {
    let Some(flat_kept) =
        kernels
            .prefill
            .topk_block_indices(runtime, flat_scores, inputs.kept_block_count)?
    else {
        return Ok(false);
    };
    let Some(pruned_kept) = kernels
        .prefill_branch_and_bound
        .select_topk_blocks_with_tier_unchecked(runtime, inputs, use_nax_tier)?
    else {
        return Ok(false);
    };
    u32_index_arrays_equal(runtime, &flat_kept, &pruned_kept)
}

/// Startup GPU capability proof comparing 4-stage convex branch-and-bound QSA
/// (`Q = 3`, `B = 135`, `KEPT = 16`) against flat `indexer_block_scores_direct`
/// plus `topk_block_indices`. Returns `Ok(Some(tg))` with the largest
/// `TG in {1024, 512, 256}` supported by this GPU's `maxTotalThreadsPerThreadgroup`.
pub(in crate::qwen4_exp::sparse) fn prove_qsa_branch_and_bound_kernels(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<Option<i32>, MlxRuntimeError> {
    let (query_count, block_count, kept_count) = (3_i32, 135_i32, 16_i32);
    let queries = deterministic_proof_bf16(runtime, &[1, 4, query_count, 128], 0.6)?;
    let block_keys = deterministic_proof_bf16(runtime, &[1, 1, block_count, 128], 1.7)?;
    let (centroids, radii) =
        build_superblock_pyramid_for_prefix(runtime, &block_keys, block_count)?;
    let complete_counts = runtime.array_from_i32(&[129, 132, 135], &[query_count])?;
    let inv_sqrt_d = (128.0_f32).sqrt().recip();
    let Some(flat_scores) = kernels.indexer_block_scores_direct(
        runtime,
        &queries,
        &block_keys,
        &complete_counts,
        block_count,
        inv_sqrt_d,
    )?
    else {
        return Ok(None);
    };
    let Some(flat_kept) = kernels
        .prefill
        .topk_block_indices(runtime, &flat_scores, kept_count)?
    else {
        return Ok(None);
    };
    let flat_i32 = runtime.astype(&flat_kept, MlxDtype::Int32)?;
    runtime.evaluate_arrays(&[&flat_i32])?;
    let flat_indices = flat_i32.to_vec_i32()?;
    let bnb_inputs = QsaBranchAndBoundInputs::from_pyramid(
        (&queries, &block_keys, &complete_counts),
        (&centroids, &radii),
        (block_count, kept_count, inv_sqrt_d),
    );
    select_proven_indirect_topk_threads(runtime, kernels, &bnb_inputs, &flat_indices)
}

fn select_proven_indirect_topk_threads(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    bnb_inputs: &QsaBranchAndBoundInputs<'_>,
    flat_indices: &[i32],
) -> Result<Option<i32>, MlxRuntimeError> {
    let mut last_error = None;
    for candidate_tg in INDIRECT_TOPK_THREADGROUP_CANDIDATES {
        match prove_branch_and_bound_candidate_tg(
            runtime,
            kernels,
            bnb_inputs,
            flat_indices,
            candidate_tg,
        ) {
            Ok(true) => return Ok(Some(candidate_tg)),
            Ok(false) => {}
            Err(err) => last_error = Some(err),
        }
    }
    match last_error {
        Some(err) => Err(err),
        None => Ok(None),
    }
}

fn prove_branch_and_bound_candidate_tg(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    bnb_inputs: &QsaBranchAndBoundInputs<'_>,
    flat_indices: &[i32],
    candidate_tg: i32,
) -> Result<bool, MlxRuntimeError> {
    let Some(pruned_kept) = kernels.branch_and_bound.select_topk_blocks_with_threads(
        runtime,
        bnb_inputs,
        candidate_tg,
    )?
    else {
        return Ok(false);
    };
    let pruned_i32 = runtime.astype(&pruned_kept, MlxDtype::Int32)?;
    runtime.evaluate_arrays(&[&pruned_i32])?;
    Ok(pruned_i32.to_vec_i32()? == flat_indices)
}
