//! Startup GPU parity proofs for Qwen 4 / Flash-Next sparse-attention Metal
//! kernels (`indexer_block_scores_direct`, M5 NAX `indexer_block_scores_prefill_nax`,
//! split-K `sparse_block_sdpa`, single-launch scalar and M5 NAX
//! `sparse_block_sdpa_prefill`, and `topk_block_indices`).

use std::collections::HashSet;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::sparse_attention_kernels::{SparseAttentionKernels, SparseBlockSdpaInputs};
use super::sparse_attention_paged_kernels::PagedSparseBlockSdpaInputs;
use super::sparse_attention_prefill_kernels::SparseAttentionPrefillKernels;

#[path = "sparse_attention_indexer_proof.rs"]
mod sparse_attention_indexer_proof;
pub(super) use sparse_attention_indexer_proof::{
    prove_indexer_direct_kernel, prove_prefill_indexer_nax_kernel,
    reference_composed_indexer_scores,
};

fn prove_core_sparse_kernels(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<bool, MlxRuntimeError> {
    Ok(prove_indexer_direct_kernel(runtime, kernels)?
        && prove_sparse_block_sdpa_kernel(runtime, kernels)?
        && prove_sparse_block_sdpa_tree_kernel(runtime, kernels)?
        && prove_sparse_block_sdpa_paged_kernel(runtime, kernels)?
        && prove_prefill_kernels(runtime, &kernels.prefill)?)
}

/// Declares and verifies the sparse-attention decode, verify, and prefill
/// kernels on this GPU against composed MLX steps before serving enables them.
pub(super) fn proven_sparse_attention_kernels(
    runtime: &MlxRuntime,
) -> Result<Option<SparseAttentionKernels>, MlxRuntimeError> {
    let mut kernels = SparseAttentionKernels::declare()?;
    if !prove_core_sparse_kernels(runtime, &kernels)? {
        return Ok(None);
    }
    // The M5 NAX prefill kernels need Metal 4 matrix units; if compilation or
    // parity declines (for example on M1-M4 GPUs), keep their fallbacks.
    if prove_prefill_sdpa_nax_kernel(runtime, &kernels.prefill).unwrap_or(false) {
        kernels.prefill.set_nax_prefill_enabled(true);
    }
    if prove_prefill_indexer_nax_kernel(runtime, &kernels.prefill).unwrap_or(false) {
        kernels.prefill.set_nax_indexer_enabled(true);
    }
    if let Ok(Some(indirect_topk_threads)) =
        super::sparse_attention_branch_and_bound::prove_qsa_branch_and_bound_kernels(
            runtime, &kernels,
        )
    {
        kernels
            .branch_and_bound
            .set_indirect_topk_threads(indirect_topk_threads);
        kernels.branch_and_bound.set_enabled(true);
    }
    if let Ok((true, nax_ok)) =
        super::sparse_attention_prefill_bnb::prove_qsa_prefill_branch_and_bound_kernels(
            runtime, &kernels,
        )
    {
        kernels.prefill_branch_and_bound.set_enabled(true);
        kernels
            .prefill_branch_and_bound
            .set_nax_scorer_enabled(nax_ok);
    }
    Ok(Some(kernels))
}

/// Verifies both prefill sparse SDPA and radix top-K Metal kernels on this GPU
/// before serving enables them.
pub(super) fn prove_prefill_kernels(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) -> Result<bool, MlxRuntimeError> {
    Ok(prove_topk_block_indices_kernel(runtime, kernels)?
        && prove_prefill_sdpa_kernel(runtime, kernels)?)
}

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelMut<'_> {
    /// Proves and installs the sparse-attention decode, verify, and prefill
    /// Metal kernels on this GPU; falls back silently to composed/gathered
    /// sparse attention if the proof declines.
    pub(crate) fn enable_sparse_attention_kernels(&mut self) {
        if let Ok(Some(sparse_kernels)) = proven_sparse_attention_kernels(&self.runtime) {
            use crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
            self.ensure_flash_next_accelerators_mut()
                .sparse_attention_kernels = Some(sparse_kernels);
        }
    }
}

pub(super) struct SparseSdpaProofCase {
    pub(super) queries: MlxArray,
    pub(super) key_slab: MlxArray,
    pub(super) value_slab: MlxArray,
    pub(super) kept_blocks: MlxArray,
    pub(super) query_ends: MlxArray,
    pub(super) complete_counts: MlxArray,
    pub(super) scale: f32,
}

impl SparseSdpaProofCase {
    pub(super) fn as_inputs(&self, compress_ratio: i32) -> SparseBlockSdpaInputs<'_> {
        SparseBlockSdpaInputs {
            queries: &self.queries,
            key_slab: &self.key_slab,
            value_slab: &self.value_slab,
            kept_blocks: &self.kept_blocks,
            query_ends: &self.query_ends,
            complete_counts: &self.complete_counts,
            compress_ratio,
            attention_scale: self.scale,
        }
    }

    pub(super) fn verify_against_dense(
        &self,
        runtime: &MlxRuntime,
        fused: Option<MlxArray>,
        kept_rows: &[&[i32]],
        query_ends: &[i32],
        compress_ratio: i32,
    ) -> Result<bool, MlxRuntimeError> {
        self.verify_against_dense_with_tolerance(
            runtime,
            fused,
            kept_rows,
            query_ends,
            compress_ratio,
            1e-3,
        )
    }

    pub(super) fn verify_against_dense_with_tolerance(
        &self,
        runtime: &MlxRuntime,
        fused: Option<MlxArray>,
        kept_rows: &[&[i32]],
        query_ends: &[i32],
        compress_ratio: i32,
        tolerance: f32,
    ) -> Result<bool, MlxRuntimeError> {
        let Some(fused) = fused else {
            return Ok(false);
        };
        let kv_heads = self.key_slab.shape()[1];
        let head_dimension = self.key_slab.shape()[3];
        let key_count = query_ends.iter().copied().max().unwrap_or(0);
        let active_keys = runtime.slice(
            &self.key_slab,
            &[0, 0, 0, 0],
            &[1, kv_heads, key_count, head_dimension],
            &[1, 1, 1, 1],
        )?;
        let active_values = runtime.slice(
            &self.value_slab,
            &[0, 0, 0, 0],
            &[1, kv_heads, key_count, head_dimension],
            &[1, 1, 1, 1],
        )?;
        let mask = proof_dense_mask(runtime, kept_rows, query_ends, key_count, compress_ratio)?;
        let reference = runtime.masked_scaled_dot_product_attention(
            &self.queries,
            &active_keys,
            &active_values,
            self.scale,
            &mask,
        )?;
        let fused_f32 = runtime.astype(&fused, MlxDtype::Float32)?;
        let reference_f32 = runtime.astype(&reference, MlxDtype::Float32)?;
        runtime.evaluate_arrays(&[&fused_f32, &reference_f32])?;
        float_arrays_agree(&fused_f32, &reference_f32, tolerance)
    }
}

pub(super) fn build_sparse_sdpa_proof_case(
    runtime: &MlxRuntime,
    slab_len: i32,
    kept_rows: &[&[i32]],
    query_ends: &[i32],
    complete_counts: &[i32],
    seeds: [f32; 3],
) -> Result<SparseSdpaProofCase, MlxRuntimeError> {
    build_sparse_sdpa_proof_case_with_geometry(
        runtime,
        (4, 2, 64),
        slab_len,
        kept_rows,
        query_ends,
        complete_counts,
        seeds,
    )
}

fn build_sparse_sdpa_proof_case_with_geometry(
    runtime: &MlxRuntime,
    (query_heads, kv_heads, head_dimension): (i32, i32, i32),
    slab_len: i32,
    kept_rows: &[&[i32]],
    query_ends: &[i32],
    complete_counts: &[i32],
    seeds: [f32; 3],
) -> Result<SparseSdpaProofCase, MlxRuntimeError> {
    let query_count = kept_rows.len() as i32;
    let kept_per_row = kept_rows.first().map_or(0, |row| row.len() as i32);
    let flat_kept: Vec<i32> = kept_rows
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect();
    Ok(SparseSdpaProofCase {
        queries: deterministic_proof_bf16(
            runtime,
            &[1, query_heads, query_count, head_dimension],
            seeds[0],
        )?,
        key_slab: deterministic_proof_bf16(
            runtime,
            &[1, kv_heads, slab_len, head_dimension],
            seeds[1],
        )?,
        value_slab: deterministic_proof_bf16(
            runtime,
            &[1, kv_heads, slab_len, head_dimension],
            seeds[2],
        )?,
        kept_blocks: runtime.astype(
            &runtime.array_from_i32(&flat_kept, &[1, query_count, kept_per_row])?,
            MlxDtype::UInt32,
        )?,
        query_ends: runtime.array_from_i32(query_ends, &[query_count])?,
        complete_counts: runtime.array_from_i32(complete_counts, &[query_count])?,
        scale: (head_dimension as f32).sqrt().recip(),
    })
}

type DefaultSdpaProofFixture = (SparseSdpaProofCase, [&'static [i32]; 2], [i32; 2]);

fn default_sdpa_proof_case(
    runtime: &MlxRuntime,
) -> Result<DefaultSdpaProofFixture, MlxRuntimeError> {
    let kept_rows: [&[i32]; 2] = [&[6, 1, 4, 2], &[7, 0, 5, 3]];
    let query_ends = [34, 35];
    let proof_case = build_sparse_sdpa_proof_case(
        runtime,
        48,
        &kept_rows,
        &query_ends,
        &[8, 8],
        [1.1, 2.3, 3.7],
    )?;
    Ok((proof_case, kept_rows, query_ends))
}

fn prove_sparse_block_sdpa_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<bool, MlxRuntimeError> {
    let (proof_case, kept_rows, query_ends) = default_sdpa_proof_case(runtime)?;
    let fused = kernels.sparse_block_sdpa(runtime, &proof_case.as_inputs(4))?;
    proof_case.verify_against_dense(runtime, fused, &kept_rows, &query_ends, 4)
}

fn prove_sparse_block_sdpa_tree_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<bool, MlxRuntimeError> {
    use super::sparse_attention_tree_kernels::{
        TREE_SPARSE_SDPA_MASK_STRIDE, TreeSparseBlockSdpaInputs,
        encode_tree_suffix_visibility_masks,
    };

    // Compare branching-tree sparse SDPA against exact dense reference on an
    // identical suffix (`past_complete_blocks = 8`, `suffix_len = 3`).
    let (proof_case, kept_rows, query_ends) = default_sdpa_proof_case(runtime)?;
    let gates = vec![-1, -1, -2, -1, -1, -1];
    let encoded =
        encode_tree_suffix_visibility_masks(2, 3, 8, &gates).expect("valid tree suffix masks");
    let suffix_masks =
        runtime.array_from_u32(&encoded, &[2, TREE_SPARSE_SDPA_MASK_STRIDE as i32])?;
    let fused = kernels.sparse_block_sdpa_tree(
        runtime,
        &TreeSparseBlockSdpaInputs {
            queries: &proof_case.queries,
            key_slab: &proof_case.key_slab,
            value_slab: &proof_case.value_slab,
            kept_blocks: &proof_case.kept_blocks,
            suffix_masks: &suffix_masks,
            past_complete_blocks: 8,
            suffix_len: 3,
            compress_ratio: 4,
            attention_scale: proof_case.scale,
        },
    )?;
    proof_case.verify_against_dense(runtime, fused, &kept_rows, &query_ends, 4)
}

fn prove_sparse_block_sdpa_paged_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<bool, MlxRuntimeError> {
    let (proof_case, kept_rows, _query_ends) = default_sdpa_proof_case(runtime)?;
    let Some(contiguous) = kernels.sparse_block_sdpa(runtime, &proof_case.as_inputs(4))? else {
        return Ok(false);
    };
    let (key_pool, value_pool, tail_key_slab, tail_value_slab, kept_physical_slots) =
        build_permuted_paged_pool_from_case(runtime, &proof_case, &kept_rows, 8, 4)?;
    let tail_counts = runtime.array_from_i32(&[2, 3], &[2])?;
    let tail_offsets = runtime.array_from_i32(&[0, 0], &[2])?;
    let Some(paged) = kernels.sparse_block_sdpa_paged(
        runtime,
        &PagedSparseBlockSdpaInputs {
            queries: &proof_case.queries,
            key_pool: &key_pool,
            value_pool: &value_pool,
            tail_key_slab: &tail_key_slab,
            tail_value_slab: &tail_value_slab,
            kept_physical_slots: &kept_physical_slots,
            tail_counts: &tail_counts,
            tail_offsets: &tail_offsets,
            attention_scale: proof_case.scale,
        },
    )?
    else {
        return Ok(false);
    };
    let contiguous_f32 = runtime.astype(&contiguous, MlxDtype::Float32)?;
    let paged_f32 = runtime.astype(&paged, MlxDtype::Float32)?;
    runtime.evaluate_arrays(&[&contiguous_f32, &paged_f32])?;
    float_arrays_agree(&paged_f32, &contiguous_f32, 0.0)
}

/// Packs blocks `0..complete_block_count` from `proof_case` into a permuted
/// `[complete_block_count, kv_heads, compress_ratio, head_dim]` pool (using
/// reversed slot order so physical_slot != logical_block_id) and extracts the
/// unfinished tail slice starting at `complete_block_count * compress_ratio`.
pub(super) fn build_permuted_paged_pool_from_case(
    runtime: &MlxRuntime,
    proof_case: &SparseSdpaProofCase,
    kept_rows: &[&[i32]],
    complete_block_count: i32,
    compress_ratio: i32,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let kv_heads = proof_case.key_slab.shape()[1];
    let head_dim = proof_case.key_slab.shape()[3];
    let complete_tokens = complete_block_count * compress_ratio;
    let reversed_order: Vec<i32> = (0..complete_block_count).rev().collect();
    let order_indices = runtime.array_from_i32(&reversed_order, &[complete_block_count])?;
    let key_pool = permute_slab_into_paged_pool(
        runtime,
        &proof_case.key_slab,
        &order_indices,
        kv_heads,
        complete_block_count,
        compress_ratio,
        head_dim,
    )?;
    let value_pool = permute_slab_into_paged_pool(
        runtime,
        &proof_case.value_slab,
        &order_indices,
        kv_heads,
        complete_block_count,
        compress_ratio,
        head_dim,
    )?;
    let slab_len = proof_case.key_slab.shape()[2];
    let tail_key_slab = runtime.slice(
        &proof_case.key_slab,
        &[0, 0, complete_tokens, 0],
        &[1, kv_heads, slab_len, head_dim],
        &[1, 1, 1, 1],
    )?;
    let tail_value_slab = runtime.slice(
        &proof_case.value_slab,
        &[0, 0, complete_tokens, 0],
        &[1, kv_heads, slab_len, head_dim],
        &[1, 1, 1, 1],
    )?;
    let kept_physical_slots =
        build_reversed_physical_slot_array(runtime, kept_rows, complete_block_count)?;
    Ok((
        key_pool,
        value_pool,
        tail_key_slab,
        tail_value_slab,
        kept_physical_slots,
    ))
}

fn permute_slab_into_paged_pool(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    order_indices: &MlxArray,
    kv_heads: i32,
    complete_block_count: i32,
    compress_ratio: i32,
    head_dim: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let complete_tokens = complete_block_count * compress_ratio;
    let complete_prefix = runtime.slice(
        slab,
        &[0, 0, 0, 0],
        &[1, kv_heads, complete_tokens, head_dim],
        &[1, 1, 1, 1],
    )?;
    let grouped = runtime.transpose_axes(
        &runtime.reshape(
            &complete_prefix,
            &[kv_heads, complete_block_count, compress_ratio, head_dim],
        )?,
        &[1, 0, 2, 3],
    )?;
    Ok(runtime.take_axis(&grouped, order_indices, 0)?)
}

fn build_reversed_physical_slot_array(
    runtime: &MlxRuntime,
    kept_rows: &[&[i32]],
    complete_block_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let query_count = kept_rows.len() as i32;
    let kept_per_row = kept_rows.first().map_or(0, |row| row.len() as i32);
    let mut flat_physical_slots = Vec::with_capacity((query_count * kept_per_row) as usize);
    for row in kept_rows {
        for &logical_block_id in *row {
            flat_physical_slots.push(complete_block_count - 1 - logical_block_id);
        }
    }
    Ok(runtime.astype(
        &runtime.array_from_i32(&flat_physical_slots, &[1, query_count, kept_per_row])?,
        MlxDtype::UInt32,
    )?)
}

fn prove_topk_block_indices_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) -> Result<bool, MlxRuntimeError> {
    // Prove both TG = 1024 (`Q = 1, 2`) and TG = 256 (`Q = 9`) specializations
    // before enabling `topk_block_indices` for decode, verify, and prefill.
    for query_count in [1, 2, 9] {
        if !prove_topk_block_indices_for_rows(runtime, kernels, query_count, 64, 4)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn prove_topk_block_indices_for_rows(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
    query_count: usize,
    block_count: usize,
    kept_count: usize,
) -> Result<bool, MlxRuntimeError> {
    let mut scores_vec = Vec::with_capacity(query_count * block_count);
    for query_row in 0..query_count {
        for block_column in 0..block_count {
            let score = if block_column + 6 >= block_count {
                f32::NEG_INFINITY
            } else if block_column % 11 == 0 {
                3.5_f32
            } else {
                ((block_column as f32) * 0.73 + (query_row as f32) * 1.9).sin() * 4.0 + 1.0
            };
            scores_vec.push(score);
        }
    }
    let scores =
        runtime.array_from_f32(&scores_vec, &[1, query_count as i32, block_count as i32])?;
    let Some(selected) = kernels.topk_block_indices(runtime, &scores, kept_count as i32)? else {
        return Ok(false);
    };
    let selected_i32 = runtime.astype(&selected, MlxDtype::Int32)?;
    runtime.evaluate_arrays(&[&selected_i32])?;
    let selected_indices = selected_i32.to_vec_i32()?;
    for query_row in 0..query_count {
        let row_scores = &scores_vec[query_row * block_count..(query_row + 1) * block_count];
        let row_selected = &selected_indices[query_row * kept_count..(query_row + 1) * kept_count];
        if !selected_topk_row_is_exact_and_ascending(row_scores, row_selected, kept_count) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn selected_topk_row_is_exact_and_ascending(
    row_scores: &[f32],
    row_selected: &[i32],
    kept_count: usize,
) -> bool {
    let mut sorted_desc: Vec<f32> = row_scores.to_vec();
    sorted_desc.sort_by(|left_score, right_score| right_score.total_cmp(left_score));
    let kth_largest_score = sorted_desc[kept_count - 1];
    if !row_selected.windows(2).all(|pair| pair[0] < pair[1]) {
        return false;
    }
    let mut seen = HashSet::new();
    row_selected.iter().all(|&block_index| {
        (0..row_scores.len() as i32).contains(&block_index)
            && seen.insert(block_index)
            && row_scores[block_index as usize] >= kth_largest_score
    })
}

fn prove_prefill_sdpa_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) -> Result<bool, MlxRuntimeError> {
    let kept_rows: [&[i32]; 3] = [&[9, 1, 6, 3, 4], &[10, 0, 7, 2, 5], &[11, 2, 8, 1, 6]];
    let query_ends = [48, 49, 51];
    let proof_case = build_sparse_sdpa_proof_case(
        runtime,
        56,
        &kept_rows,
        &query_ends,
        &[12, 12, 12],
        [1.4, 2.1, 3.3],
    )?;
    let fused = kernels.sparse_block_sdpa_prefill_with_heads_per_simd(
        runtime,
        &proof_case.as_inputs(4),
        2,
    )?;
    proof_case.verify_against_dense(runtime, fused, &kept_rows, &query_ends, 4)
}

/// Proves the M5 NAX sparse prefill SDPA kernel on Qwen 4's real geometry
/// (`GQA_RATIO = 8`, `D = 256`, `COMPRESS = 4`) with uneven odd query count,
/// mixed overlapping/disjoint kept blocks, and varying unfinished tails.
pub(super) fn prove_prefill_sdpa_nax_kernel(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
) -> Result<bool, MlxRuntimeError> {
    prove_prefill_sdpa_nax_schedule(
        runtime,
        kernels,
        super::sparse_attention_prefill_kernels::DEFAULT_NAX_PREFILL_Q_TILE,
        super::sparse_attention_prefill_kernels::DEFAULT_NAX_PREFILL_TILE_KEYS,
    )
}

pub(super) fn prove_prefill_sdpa_nax_schedule(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionPrefillKernels,
    q_tile: i32,
    tile_keys: i32,
) -> Result<bool, MlxRuntimeError> {
    // 5 queries (odd, covering 1 full 4-query tile + 1 partial 1-query tail):
    // q0 & q1 share 3/5 blocks, q2 & q3 are disjoint from q0/q1 (tests all 3
    // buckets in Q_TILE=4), q4 tests partial-tile masking; tail_counts = 0,1,2,3,0.
    let kept_rows: [&[i32]; 5] = [
        &[9, 1, 6, 3, 4],
        &[10, 1, 6, 3, 5],
        &[11, 0, 7, 2, 8],
        &[12, 0, 7, 13, 14],
        &[15, 2, 4, 8, 10],
    ];
    let query_ends = [64, 65, 66, 67, 68];
    let complete_counts = [16, 16, 16, 16, 17];
    let proof_case = build_qwen4_nax_sdpa_proof_case(
        runtime,
        72,
        &kept_rows,
        &query_ends,
        &complete_counts,
        [1.4, 2.1, 3.3],
    )?;
    let fused = kernels.sparse_block_sdpa_prefill_nax_with_schedule(
        runtime,
        &proof_case.as_inputs(4),
        q_tile,
        tile_keys,
    )?;
    // Allow 1 ULP of bfloat16 at D=256 output magnitudes (<= 0.5 -> 2^-9 = 0.001953125),
    // since NAX fp16-weighted matrix-unit accumulation rounds differently from MLX's
    // dense masked SDPA across tile boundaries.
    proof_case.verify_against_dense_with_tolerance(runtime, fused, &kept_rows, &query_ends, 4, 2e-3)
}

pub(super) fn build_qwen4_nax_sdpa_proof_case(
    runtime: &MlxRuntime,
    slab_len: i32,
    kept_rows: &[&[i32]],
    query_ends: &[i32],
    complete_counts: &[i32],
    seeds: [f32; 3],
) -> Result<SparseSdpaProofCase, MlxRuntimeError> {
    build_sparse_sdpa_proof_case_with_geometry(
        runtime,
        (16, 2, 256),
        slab_len,
        kept_rows,
        query_ends,
        complete_counts,
        seeds,
    )
}

pub(crate) fn deterministic_proof_bf16(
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
    kept_blocks: &[&[i32]],
    query_ends: &[i32],
    key_count: i32,
    compress_ratio: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let row_count = kept_blocks.len() as i32;
    let mut mask = vec![0.0_f32; kept_blocks.len() * key_count as usize];
    for (row_index, blocks) in kept_blocks.iter().enumerate() {
        let row_offset = row_index * key_count as usize;
        for &block_id in *blocks {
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
        &runtime.array_from_f32(&mask, &[1, 1, row_count, key_count])?,
        &zero,
    )?)
}

pub(crate) fn float_arrays_agree(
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
