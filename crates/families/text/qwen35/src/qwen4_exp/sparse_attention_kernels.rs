//! Fused Metal kernels for Qwen 4 / Flash-Next long-context sparse attention
//! decode and multi-row speculative verification (`1..=16` query rows):
//!
//! 1. `indexer_block_scores_direct`: reads bfloat16 `block_keys` directly
//!    without materializing a float32 copy of the full block-key table or the
//!    `[1, H_IDX, Q, B]` dot-product tensor.
//! 2. `sparse_block_sdpa` + `sparse_block_sdpa_reduce`: 2-launch split-K
//!    block-indexed GQA SDPA reading `key_slab` and `value_slab` in place via
//!    `kept_blocks`, eliminating block sorting, per-query K/V gathers, and
//!    intermediate `[Q, KV_HEADS, budget, D]` DRAM copies.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{
    dtype as dtype_template_argument, integer as integer_template_argument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_INDEXER_BLOCK_SCORES_DIRECT, ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA,
    ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_REDUCE,
};

/// Maximum query rows handled by the in-place block-indexed sparse GQA SDPA
/// kernels (covers 1-row decode, 2..4-row MTP verify, and 16-row wide copy).
pub const SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS: i32 = 16;
/// Maximum query rows routed to the direct bf16->f32 indexer block-scoring
/// kernel. Profiling with `mlx-performance-profiler` at K=12K..49K proved
/// 1.42x-2.66x GPU speedup for Q=1..4 (bit-exact `0.00e0`), whereas MLX's
/// matrix-unit GEMM wins at Q=16 (`187.8 us` vs `428.6 us`).
pub const INDEXER_DIRECT_MAX_QUERY_ROWS: i32 = 4;
const INDEXER_SIMDGROUPS_PER_THREADGROUP: i32 = 4;
const SIMD_WIDTH: i32 = 32;
const DEFAULT_SPLIT_K: i32 = 16;
const SMALL_KEPT_SPLIT_K: i32 = 4;
/// Crossover multiple of `token_budget` where in-place block-indexed sparse
/// SDPA beats dense masked SDPA (`mlx-performance-profiler` verified at K=4096:
/// Q=3 `108.9 us` vs `133.9 us` dense; Q=1 crosses right above 4096).
const IN_PLACE_SPARSE_BUDGET_MULTIPLE: i32 = 2;

/// Validates query count and sparse block geometry, returning `kept_blocks * compress_ratio`.
#[must_use]
pub(super) fn sparse_token_budget(
    query_count: i32,
    kept_block_count: i32,
    compress_ratio: i32,
) -> Option<i32> {
    if !(1..=SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS).contains(&query_count)
        || kept_block_count <= 0
        || compress_ratio <= 0
    {
        return None;
    }
    Some(kept_block_count.saturating_mul(compress_ratio))
}

/// True when `query_count` and `key_count` lie past the profiler-verified
/// crossover where in-place block-indexed sparse GQA SDPA beats dense masked
/// SDPA (without the 3x DRAM gather amplification of per-query K/V copies).
#[must_use]
pub fn should_use_in_place_sparse_attention(
    query_count: i32,
    key_count: i32,
    kept_block_count: i32,
    compress_ratio: i32,
) -> bool {
    let Some(token_budget) = sparse_token_budget(query_count, kept_block_count, compress_ratio)
    else {
        return false;
    };
    let crossover_key_count = token_budget.saturating_mul(IN_PLACE_SPARSE_BUDGET_MULTIPLE);
    if query_count == 1 {
        key_count > crossover_key_count
    } else {
        key_count >= crossover_key_count
    }
}

/// Declared Metal kernels for Qwen 4 / Flash-Next sparse decode/verify attention.
#[derive(Debug)]
pub struct SparseAttentionKernels {
    indexer_block_scores_direct: MlxMetalKernel,
    sparse_block_sdpa: MlxMetalKernel,
    sparse_block_sdpa_reduce: MlxMetalKernel,
}

/// Validated inputs for one in-place block-indexed sparse GQA SDPA launch.
pub struct SparseBlockSdpaInputs<'a> {
    pub queries: &'a MlxArray,
    pub key_slab: &'a MlxArray,
    pub value_slab: &'a MlxArray,
    pub kept_blocks: &'a MlxArray,
    pub query_ends: &'a MlxArray,
    pub complete_counts: &'a MlxArray,
    pub compress_ratio: i32,
    pub attention_scale: f32,
}

impl SparseAttentionKernels {
    /// Declares all three sparse-attention decode/verify Metal kernels.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            indexer_block_scores_direct: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_INDEXER_BLOCK_SCORES_DIRECT,
                &[],
            )?,
            sparse_block_sdpa: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA, &[])?,
            sparse_block_sdpa_reduce: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_REDUCE,
                &[],
            )?,
        })
    }

    /// Computes `[1, Q, B]` float32 masked indexer block scores directly from
    /// bfloat16 `queries` (`[1, H_IDX, Q, D]`) and `block_keys` (`[1, 1, B_CAP, D]`),
    /// returning `Ok(None)` when shapes or dtypes fall outside the proven contract.
    pub fn indexer_block_scores_direct(
        &self,
        runtime: &MlxRuntime,
        queries: &MlxArray,
        block_keys: &MlxArray,
        complete_counts: &MlxArray,
        block_count: i32,
        inverse_sqrt_head_dimension: f32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((head_count, query_count, head_dimension)) =
            validated_indexer_block_geometry(queries, block_keys, complete_counts, block_count)
        else {
            return Ok(None);
        };
        let block_count_array = runtime.array_from_i32(&[block_count], &[1])?;
        let scale_scalar = runtime.full(&[], inverse_sqrt_head_dimension, MlxDtype::Float32)?;
        let rounded_blocks = ((block_count + INDEXER_SIMDGROUPS_PER_THREADGROUP - 1)
            / INDEXER_SIMDGROUPS_PER_THREADGROUP)
            * INDEXER_SIMDGROUPS_PER_THREADGROUP;
        let outputs = runtime.apply_metal_kernel(
            &self.indexer_block_scores_direct,
            &[
                queries,
                block_keys,
                complete_counts,
                &block_count_array,
                &scale_scalar,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, query_count, block_count],
                MlxDtype::Float32,
            )],
            [SIMD_WIDTH, rounded_blocks, 1],
            [SIMD_WIDTH, INDEXER_SIMDGROUPS_PER_THREADGROUP, 1],
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("H_IDX", head_count),
                integer_template_argument("D", head_dimension),
            ],
        )?;
        Ok(outputs.into_iter().next())
    }

    /// Executes 2-launch split-K in-place block-indexed sparse GQA SDPA over
    /// `key_slab` and `value_slab`, returning `[1, Q_HEADS, Q, D]` bfloat16, or
    /// `Ok(None)` when shapes/dtypes fall outside the proven contract.
    pub fn sparse_block_sdpa(
        &self,
        runtime: &MlxRuntime,
        inputs: &SparseBlockSdpaInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some(geometry) = validated_sdpa_geometry(inputs) else {
            return Ok(None);
        };
        let [partial_out, partial_m, partial_l] =
            self.launch_sparse_block_sdpa_partials(runtime, inputs, &geometry)?;
        self.launch_sparse_block_sdpa_reduce(
            runtime,
            &partial_out,
            &partial_m,
            &partial_l,
            &geometry,
        )
    }

    fn launch_sparse_block_sdpa_partials(
        &self,
        runtime: &MlxRuntime,
        inputs: &SparseBlockSdpaInputs<'_>,
        geometry: &SdpaGeometry,
    ) -> Result<[MlxArray; 3], MlxRuntimeError> {
        let kept_u32 = if inputs.kept_blocks.dtype() == MlxDtype::UInt32 {
            inputs.kept_blocks.retain()?
        } else {
            runtime.astype(inputs.kept_blocks, MlxDtype::UInt32)?
        };
        let scale_scalar = runtime.full(&[], inputs.attention_scale, MlxDtype::Float32)?;
        let partials = runtime.apply_metal_kernel(
            &self.sparse_block_sdpa,
            &[
                inputs.queries,
                inputs.key_slab,
                inputs.value_slab,
                &kept_u32,
                inputs.query_ends,
                inputs.complete_counts,
                &scale_scalar,
            ],
            &[
                MlxMetalKernelOutput::new(
                    vec![
                        geometry.query_count,
                        geometry.query_heads,
                        geometry.split_k,
                        geometry.head_dimension,
                    ],
                    MlxDtype::Float32,
                ),
                MlxMetalKernelOutput::new(
                    vec![geometry.query_count, geometry.query_heads, geometry.split_k],
                    MlxDtype::Float32,
                ),
                MlxMetalKernelOutput::new(
                    vec![geometry.query_count, geometry.query_heads, geometry.split_k],
                    MlxDtype::Float32,
                ),
            ],
            [
                SIMD_WIDTH * geometry.split_k,
                geometry.gqa_ratio * geometry.kv_heads,
                geometry.query_count,
            ],
            [SIMD_WIDTH, geometry.gqa_ratio, 1],
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("GQA_RATIO", geometry.gqa_ratio),
                integer_template_argument("D", geometry.head_dimension),
                integer_template_argument("COMPRESS", inputs.compress_ratio),
                integer_template_argument("SPLIT_K", geometry.split_k),
            ],
        )?;
        partials
            .try_into()
            .map_err(|_| MlxRuntimeError::RuntimeOperation {
                operation: "launch sparse block SDPA partials",
                description: "expected 3 partial outputs from sparse_block_sdpa".to_owned(),
            })
    }

    fn launch_sparse_block_sdpa_reduce(
        &self,
        runtime: &MlxRuntime,
        partial_out: &MlxArray,
        partial_m: &MlxArray,
        partial_l: &MlxArray,
        geometry: &SdpaGeometry,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let reduced = runtime.apply_metal_kernel(
            &self.sparse_block_sdpa_reduce,
            &[partial_out, partial_m, partial_l],
            &[MlxMetalKernelOutput::new(
                vec![
                    1,
                    geometry.query_heads,
                    geometry.query_count,
                    geometry.head_dimension,
                ],
                MlxDtype::BFloat16,
            )],
            [SIMD_WIDTH, geometry.query_heads, geometry.query_count],
            [SIMD_WIDTH, 1, 1],
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("D", geometry.head_dimension),
                integer_template_argument("SPLIT_K", geometry.split_k),
            ],
        )?;
        Ok(reduced.into_iter().next())
    }
}

fn validated_indexer_block_geometry(
    queries: &MlxArray,
    block_keys: &MlxArray,
    complete_counts: &MlxArray,
    block_count: i32,
) -> Option<(i32, i32, i32)> {
    let query_shape = queries.shape();
    let key_shape = block_keys.shape();
    let dtypes_and_ranks_ok = queries.dtype() == MlxDtype::BFloat16
        && block_keys.dtype() == MlxDtype::BFloat16
        && complete_counts.dtype() == MlxDtype::Int32
        && query_shape.len() == 4
        && key_shape.len() == 4
        && query_shape[0] == 1
        && key_shape[0] == 1
        && key_shape[1] == 1;
    if !dtypes_and_ranks_ok {
        return None;
    }
    let head_count = query_shape[1];
    let query_count = query_shape[2];
    let head_dimension = query_shape[3];
    let dims_ok = (1..=INDEXER_DIRECT_MAX_QUERY_ROWS).contains(&query_count)
        && head_dimension > 0
        && head_dimension % SIMD_WIDTH == 0
        && key_shape[3] == head_dimension
        && block_count > 0
        && key_shape[2] >= block_count;
    dims_ok.then_some((head_count, query_count, head_dimension))
}

struct SdpaGeometry {
    query_heads: i32,
    kv_heads: i32,
    gqa_ratio: i32,
    query_count: i32,
    head_dimension: i32,
    split_k: i32,
}

fn sdpa_dtypes_and_ranks_match(inputs: &SparseBlockSdpaInputs<'_>) -> bool {
    let query_shape = inputs.queries.shape();
    let key_shape = inputs.key_slab.shape();
    let kept_shape = inputs.kept_blocks.shape();
    let dtypes_match = [
        inputs.queries.dtype() == MlxDtype::BFloat16,
        inputs.key_slab.dtype() == MlxDtype::BFloat16,
        inputs.value_slab.dtype() == MlxDtype::BFloat16,
        inputs.query_ends.dtype() == MlxDtype::Int32,
        inputs.complete_counts.dtype() == MlxDtype::Int32,
    ]
    .into_iter()
    .all(std::convert::identity);
    let shapes_match = [
        query_shape.len() == 4,
        key_shape.len() == 4,
        inputs.value_slab.shape() == key_shape,
        kept_shape.len() == 3,
        query_shape.first().copied() == Some(1),
        key_shape.first().copied() == Some(1),
        kept_shape.first().copied() == Some(1),
    ]
    .into_iter()
    .all(std::convert::identity);
    dtypes_match && shapes_match
}

fn validated_sdpa_geometry(inputs: &SparseBlockSdpaInputs<'_>) -> Option<SdpaGeometry> {
    if !sdpa_dtypes_and_ranks_match(inputs) {
        return None;
    }
    let query_shape = inputs.queries.shape();
    let key_shape = inputs.key_slab.shape();
    let kept_shape = inputs.kept_blocks.shape();
    let (query_heads, query_count, head_dimension) =
        (query_shape[1], query_shape[2], query_shape[3]);
    let kv_heads = key_shape[1];
    let kept_block_count = kept_shape[2];
    let dimensions_valid = [
        (1..=SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS).contains(&query_count),
        kv_heads > 0,
        query_heads > 0,
        kv_heads > 0 && query_heads % kv_heads == 0,
        head_dimension > 0,
        head_dimension % SIMD_WIDTH == 0,
        key_shape[3] == head_dimension,
        kept_shape[1] == query_count,
        kept_block_count > 0,
        inputs.compress_ratio > 0,
    ]
    .into_iter()
    .all(std::convert::identity);
    if !dimensions_valid {
        return None;
    }
    let gqa_ratio = query_heads / kv_heads;
    // Threadgroup size is `32 * gqa_ratio` (<= 1024) and tile SRAM (`4 * COMPRESS * D`) <= 16 KB.
    if gqa_ratio * SIMD_WIDTH > 1024 || 4 * inputs.compress_ratio * head_dimension > 16_384 {
        return None;
    }
    let split_k = if kept_block_count >= DEFAULT_SPLIT_K * 2 {
        DEFAULT_SPLIT_K
    } else {
        SMALL_KEPT_SPLIT_K
    };
    Some(SdpaGeometry {
        query_heads,
        kv_heads,
        gqa_ratio,
        query_count,
        head_dimension,
        split_k,
    })
}

/// Declares and verifies the sparse-attention decode/verify kernels on this
/// GPU against composed MLX steps before serving enables them.
pub(super) fn proven_sparse_attention_kernels(
    runtime: &MlxRuntime,
) -> Result<Option<SparseAttentionKernels>, MlxRuntimeError> {
    let kernels = SparseAttentionKernels::declare()?;
    if !prove_indexer_direct_kernel(runtime, &kernels)?
        || !prove_sparse_block_sdpa_kernel(runtime, &kernels)?
    {
        return Ok(None);
    }
    Ok(Some(kernels))
}

impl crate::qwen3_5_core::model::Qwen3_5ModelBase {
    /// Proves and installs the sparse-attention decode/verify Metal kernels
    /// on this GPU; falls back silently to composed/gathered sparse attention
    /// if the proof declines.
    pub(super) fn enable_sparse_attention_kernels(&mut self) {
        if let Ok(Some(sparse_kernels)) = proven_sparse_attention_kernels(&self.runtime) {
            self.optional_accelerators.sparse_attention_kernels = Some(sparse_kernels);
        }
    }
}

fn prove_indexer_direct_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<bool, MlxRuntimeError> {
    let queries = deterministic_proof_bf16(runtime, &[1, 4, 2, 64], 0.7)?;
    let block_keys = deterministic_proof_bf16(runtime, &[1, 1, 12, 64], 1.3)?;
    let complete_counts = runtime.array_from_i32(&[8, 10], &[2])?;
    let inv_sqrt_d = (64.0_f32).sqrt().recip();
    let Some(direct) = kernels.indexer_block_scores_direct(
        runtime,
        &queries,
        &block_keys,
        &complete_counts,
        12,
        inv_sqrt_d,
    )?
    else {
        return Ok(false);
    };
    let products = runtime.matmul(
        &runtime.astype(&queries, MlxDtype::Float32)?,
        &runtime.transpose_axes(
            &runtime.astype(&block_keys, MlxDtype::Float32)?,
            &[0, 1, 3, 2],
        )?,
    )?;
    let reference = super::sparse_attention::composed_masked_block_scores(
        runtime,
        &products,
        &complete_counts,
        2,
        12,
        inv_sqrt_d,
    )
    .map_err(|execution_error| MlxRuntimeError::RuntimeOperation {
        operation: "prove direct indexer block scores",
        description: execution_error.to_string(),
    })?;
    runtime.evaluate_arrays(&[&direct, &reference])?;
    float_arrays_agree(&direct, &reference, 1e-4)
}

struct SparseSdpaProofCase {
    queries: MlxArray,
    key_slab: MlxArray,
    value_slab: MlxArray,
    kept_blocks: MlxArray,
    query_ends: MlxArray,
    complete_counts: MlxArray,
    scale: f32,
}

fn build_sparse_sdpa_proof_case(
    runtime: &MlxRuntime,
) -> Result<SparseSdpaProofCase, MlxRuntimeError> {
    let queries = deterministic_proof_bf16(runtime, &[1, 4, 2, 64], 1.1)?;
    let key_slab = deterministic_proof_bf16(runtime, &[1, 2, 48, 64], 2.3)?;
    let value_slab = deterministic_proof_bf16(runtime, &[1, 2, 48, 64], 3.7)?;
    let kept_blocks = runtime.astype(
        &runtime.array_from_i32(&[6, 1, 4, 2, 7, 0, 5, 3], &[1, 2, 4])?,
        MlxDtype::UInt32,
    )?;
    let query_ends = runtime.array_from_i32(&[34, 35], &[2])?;
    let complete_counts = runtime.array_from_i32(&[8, 8], &[2])?;
    Ok(SparseSdpaProofCase {
        queries,
        key_slab,
        value_slab,
        kept_blocks,
        query_ends,
        complete_counts,
        scale: (64.0_f32).sqrt().recip(),
    })
}

fn prove_sparse_block_sdpa_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<bool, MlxRuntimeError> {
    let proof_case = build_sparse_sdpa_proof_case(runtime)?;
    let Some(fused) = kernels.sparse_block_sdpa(
        runtime,
        &SparseBlockSdpaInputs {
            queries: &proof_case.queries,
            key_slab: &proof_case.key_slab,
            value_slab: &proof_case.value_slab,
            kept_blocks: &proof_case.kept_blocks,
            query_ends: &proof_case.query_ends,
            complete_counts: &proof_case.complete_counts,
            compress_ratio: 4,
            attention_scale: proof_case.scale,
        },
    )?
    else {
        return Ok(false);
    };
    let active_keys = runtime.slice(
        &proof_case.key_slab,
        &[0, 0, 0, 0],
        &[1, 2, 35, 64],
        &[1, 1, 1, 1],
    )?;
    let active_values = runtime.slice(
        &proof_case.value_slab,
        &[0, 0, 0, 0],
        &[1, 2, 35, 64],
        &[1, 1, 1, 1],
    )?;
    let mask = proof_dense_mask(runtime, &[[6, 1, 4, 2], [7, 0, 5, 3]], &[34, 35], 35, 4)?;
    let reference = runtime.masked_scaled_dot_product_attention(
        &proof_case.queries,
        &active_keys,
        &active_values,
        proof_case.scale,
        &mask,
    )?;
    let fused_f32 = runtime.astype(&fused, MlxDtype::Float32)?;
    let reference_f32 = runtime.astype(&reference, MlxDtype::Float32)?;
    runtime.evaluate_arrays(&[&fused_f32, &reference_f32])?;
    float_arrays_agree(&fused_f32, &reference_f32, 1e-3)
}

fn deterministic_proof_bf16(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let element_count: usize = shape.iter().map(|dim| *dim as usize).product();
    let values: Vec<f32> = (0..element_count)
        .map(|index| ((index as f32) * 0.037 + seed).sin() * 0.4)
        .collect();
    Ok(runtime.astype(&runtime.array_from_f32(&values, shape)?, MlxDtype::BFloat16)?)
}

fn proof_dense_mask(
    runtime: &MlxRuntime,
    kept_blocks: &[[i32; 4]; 2],
    query_ends: &[i32; 2],
    key_count: i32,
    compress_ratio: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut mask = vec![0.0_f32; 2 * key_count as usize];
    for (row_index, blocks) in kept_blocks.iter().enumerate() {
        let row_offset = row_index * key_count as usize;
        for &block_id in blocks {
            for sub in 0..compress_ratio {
                mask[row_offset + (block_id * compress_ratio + sub) as usize] = 1.0;
            }
        }
        let tail_start = (query_ends[row_index] / compress_ratio) * compress_ratio;
        for tail_pos in tail_start..query_ends[row_index] {
            mask[row_offset + tail_pos as usize] = 1.0;
        }
    }
    let zero = runtime.zeros(&[1], MlxDtype::Float32)?;
    Ok(runtime.greater(
        &runtime.array_from_f32(&mask, &[1, 1, 2, key_count])?,
        &zero,
    )?)
}

fn float_arrays_agree(
    actual: &MlxArray,
    expected: &MlxArray,
    tolerance: f32,
) -> Result<bool, MlxRuntimeError> {
    let actual_values = actual.to_vec_f32()?;
    let expected_values = expected.to_vec_f32()?;
    if actual_values.len() != expected_values.len() {
        return Ok(false);
    }
    for (left, right) in actual_values.iter().zip(expected_values.iter()) {
        if left.is_infinite() && right.is_infinite() && left.signum() == right.signum() {
            continue;
        }
        if !left.is_finite() || !right.is_finite() || (left - right).abs() > tolerance {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
#[path = "sparse_attention_kernels_tests.rs"]
mod sparse_attention_kernels_tests;
