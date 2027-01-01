//! Startup GPU parity proofs for Qwen 4 / Flash-Next sparse-attention indexer
//! block-scoring Metal kernels (`indexer_block_scores_direct` and M5 NAX
//! `indexer_block_scores_prefill_nax`).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::super::sparse_attention_indexer_folding::composed_masked_block_scores;
use super::super::sparse_attention_kernels::SparseAttentionKernels;
use super::super::sparse_attention_prefill_kernels::{
    DEFAULT_NAX_INDEXER_B_TILE, DEFAULT_NAX_INDEXER_Q_TILE, PrefillIndexerBlockScoreInputs,
    SparseAttentionPrefillKernels,
};
use super::{deterministic_proof_bf16, float_arrays_agree};

pub(crate) fn prove_indexer_direct_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<bool, MlxRuntimeError> {
    // Prove both single-tile `Q <= 4, D = 64` (`VEC_W = 2`) and multi-tile
    // `Q = 7, D = 128` (`grid.z = 2`, partial tile `q >= NQ`, `VEC_W = 4`).
    let cases: &[(i32, i32, i32, &[i32])] = &[
        (2, 64, 12, &[8, 10]),
        (7, 128, 24, &[10, 12, 14, 16, 18, 20, 22]),
    ];
    for &(query_count, head_dimension, block_count, complete_values) in cases {
        let queries = deterministic_proof_bf16(runtime, &[1, 4, query_count, head_dimension], 0.7)?;
        let block_keys =
            deterministic_proof_bf16(runtime, &[1, 1, block_count, head_dimension], 1.3)?;
        let complete_counts = runtime.array_from_i32(complete_values, &[query_count])?;
        let inverse_sqrt_head_dimension = (head_dimension as f32).sqrt().recip();
        let direct = kernels.indexer_block_scores_direct(
            runtime,
            &queries,
            &block_keys,
            &complete_counts,
            block_count,
            inverse_sqrt_head_dimension,
        )?;
        let inputs = PrefillIndexerBlockScoreInputs {
            queries: &queries,
            block_keys: &block_keys,
            complete_counts: &complete_counts,
            block_count,
            inverse_sqrt_head_dimension,
        };
        if !verify_indexer_scores_against_composed(
            runtime,
            direct,
            &inputs,
            "prove direct indexer block scores",
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Verifies the M5 NAX fused prefill indexer block-scoring kernel against the
/// composed float32 reference across full + partial `(Q_TILE, B_TILE)` tiles
/// and causally masked tiles (`D = 128`, `Q = 37`, `B = 69`).
pub(crate) fn prove_prefill_indexer_nax_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) -> Result<bool, MlxRuntimeError> {
    let query_count = 37;
    let block_count = 69;
    let queries = deterministic_proof_bf16(runtime, &[1, 4, query_count, 128], 0.41)?;
    let block_keys = deterministic_proof_bf16(runtime, &[1, 1, block_count, 128], 1.17)?;
    // Mix early causal cutoffs (triggering full-tile causal early-out on block_base >= 32)
    // with partially masked and unmasked rows across the second Q tile.
    let complete_values: Vec<i32> = (0..query_count)
        .map(|row| {
            if row < 32 {
                20 + (row / 4)
            } else {
                52 + (row - 32) * 3
            }
        })
        .collect();
    let complete_counts = runtime.array_from_i32(&complete_values, &[query_count])?;
    let inputs = PrefillIndexerBlockScoreInputs {
        queries: &queries,
        block_keys: &block_keys,
        complete_counts: &complete_counts,
        block_count,
        inverse_sqrt_head_dimension: (128.0_f32).sqrt().recip(),
    };
    let nax_scores = kernels.indexer_block_scores_prefill_nax_with_tile(
        runtime,
        &inputs,
        (DEFAULT_NAX_INDEXER_Q_TILE, DEFAULT_NAX_INDEXER_B_TILE),
    )?;
    verify_indexer_scores_against_composed(
        runtime,
        nax_scores,
        &inputs,
        "prove prefill NAX indexer block scores",
    )
}

fn verify_indexer_scores_against_composed(
    runtime: &MlxRuntime,
    candidate_scores: Option<MlxArray>,
    inputs: &PrefillIndexerBlockScoreInputs<'_>,
    operation: &'static str,
) -> Result<bool, MlxRuntimeError> {
    let Some(candidate_scores) = candidate_scores else {
        return Ok(false);
    };
    let reference = reference_composed_indexer_scores(runtime, inputs, operation)?;
    runtime.evaluate_arrays(&[&candidate_scores, &reference])?;
    float_arrays_agree(&candidate_scores, &reference, 1e-4)
}

pub(crate) fn reference_composed_indexer_scores(
    runtime: &MlxRuntime,
    inputs: &PrefillIndexerBlockScoreInputs<'_>,
    operation: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    let query_count = inputs.queries.shape()[2];
    let head_dimension = inputs.queries.shape()[3];
    let sliced_keys;
    let active_keys = if inputs.block_keys.shape()[2] == inputs.block_count {
        inputs.block_keys
    } else {
        sliced_keys = runtime.slice(
            inputs.block_keys,
            &[0, 0, 0, 0],
            &[1, 1, inputs.block_count, head_dimension],
            &[1, 1, 1, 1],
        )?;
        &sliced_keys
    };
    let products = runtime.matmul(
        &runtime.astype(inputs.queries, MlxDtype::Float32)?,
        &runtime.transpose_axes(
            &runtime.astype(active_keys, MlxDtype::Float32)?,
            &[0, 1, 3, 2],
        )?,
    )?;
    composed_masked_block_scores(
        runtime,
        &products,
        inputs.complete_counts,
        query_count,
        inputs.block_count,
        inputs.inverse_sqrt_head_dimension,
    )
    .map_err(|execution_error| MlxRuntimeError::RuntimeOperation {
        operation,
        description: execution_error.to_string(),
    })
}
