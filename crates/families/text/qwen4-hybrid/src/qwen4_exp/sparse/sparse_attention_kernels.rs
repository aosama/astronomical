//! Fused Metal kernels for Qwen 4 / Flash-Next long-context sparse attention
//! decode, multi-row speculative verification (`1..=16` query rows), and
//! prefill (`Q > 16`, delegated to `sparse_attention_prefill_kernels`):
//!
//! 1. `indexer_block_scores_direct`: reads bfloat16 `block_keys` directly
//!    without materializing a float32 copy of the full block-key table or the
//!    `[1, H_IDX, Q, B]` dot-product tensor.
//! 2. `sparse_block_sdpa` / `sparse_block_sdpa_paged` + `sparse_block_sdpa_reduce`:
//!    2-launch split-K block-indexed GQA SDPA reading contiguous `key_slab`/
//!    `value_slab` or paged pool slabs in place via `kept_blocks` /
//!    `kept_physical_slots`, eliminating block sorting, per-query K/V gathers,
//!    and intermediate `[Q, KV_HEADS, budget, D]` DRAM copies.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{
    dtype as dtype_template_argument, integer as integer_template_argument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_HYBRID_INDEXER_BLOCK_SCORES_DIRECT,
    ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_BLOCK_SDPA,
    ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_BLOCK_SDPA_REDUCE,
};

/// Maximum query rows handled by the in-place block-indexed sparse GQA SDPA
/// kernels (covers 1-row decode, 2..4-row MTP verify, and 16-row wide copy).
pub const SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS: i32 = 16;
/// Maximum query rows routed to the direct bf16->f32 indexer block-scoring
/// kernel (`Q = 1..=8`, tiled in 4-row register chunks across `grid.z` so
/// 5..=8-row speculative verification windows avoid the float32 composed
/// fallback without register spilling, #3175).
pub const INDEXER_DIRECT_MAX_QUERY_ROWS: i32 = 8;
const INDEXER_DIRECT_QUERY_TILE: i32 = 4;
const INDEXER_SIMDGROUPS_PER_THREADGROUP: i32 = 4;
const INDEXER_BLOCKS_PER_SIMDGROUP: i32 = 16;
pub(super) const SIMD_WIDTH: i32 = 32;
pub(super) const WIDE_KEPT_SPLIT_K: i32 = 32;
pub(super) const DEFAULT_SPLIT_K: i32 = 16;
pub(super) const SMALL_KEPT_SPLIT_K: i32 = 4;
/// Crossover multiple of `token_budget` where in-place block-indexed sparse
/// SDPA beats 1-launch fused mask + dense masked SDPA for single-token decode
/// (`Q = 1`; crosses right above `2 * token_budget` = `4,096`). Multi-row
/// verification (`Q = 2..=16`) crosses immediately past `1 * token_budget`
/// (`K > 2,048`): 12-round `mlx-performance-profiler` verdicts across 10 Qwen 4
/// layers proved `sparse_block_sdpa` beats even 1-launch fused mask + dense SDPA
/// by `-21.1%` to `-67.5%` GPU time (12/12 rounds across `Q = 4, 6, 8` at
/// `K = 2,304..3,584`) while eliminating the 25-launch/layer
/// `build_sparse_tree_mask` fallback.
const IN_PLACE_SPARSE_SINGLE_ROW_DECODE_BUDGET_MULTIPLE: i32 = 2;
/// Crossover multiple of `token_budget` where the scalar zero-SRAM prefill
/// sparse SDPA (`Q > 16`, `HEADS_PER_SIMD = 2`, used on pre-M5 GPUs) beats
/// dense masked SDPA (`K = 10,240`, `5 * 2,048`: `5.73 ms` vs `6.15 ms`).
const IN_PLACE_SPARSE_PREFILL_SCALAR_BUDGET_MULTIPLE: i32 = 5;
/// Crossover multiple of `token_budget` where the register-to-register M5 NAX
/// sparse prefill SDPA (`Q_TILE = 2`, `D_SPLITS = 4`, #3704) beats dense
/// masked SDPA: 12-round `mlx-performance-profiler` verdicts proved `nax_q2_d4`
/// beats even folded dense masked SDPA by `-41.5%` at `K = 4,096` (`5.25 ms` vs
/// `8.44 ms` folded / `10.46 ms` un-folded, 12/12 rounds), `-52.7%` at `K = 6,144`,
/// and `-66.1%` at `K = 8,192`, so M5 NAX crosses immediately past `1 * token_budget`.
const IN_PLACE_SPARSE_PREFILL_NAX_BUDGET_MULTIPLE: i32 = 1;

/// Validates positive query count and sparse block geometry, returning
/// `kept_blocks * compress_ratio`.
#[must_use]
pub(super) fn sparse_token_budget(
    query_count: i32,
    kept_block_count: i32,
    compress_ratio: i32,
) -> Option<i32> {
    if query_count <= 0 || kept_block_count <= 0 || compress_ratio <= 0 {
        return None;
    }
    Some(kept_block_count.saturating_mul(compress_ratio))
}

/// True when `query_count` and `key_count` lie past the profiler-verified
/// crossover where in-place block-indexed sparse GQA SDPA (split-K for decode
/// `1..=16`, single-launch M5 NAX or scalar for prefill `Q > 16`) beats dense
/// masked SDPA.
#[must_use]
pub fn should_use_in_place_sparse_attention(
    query_count: i32,
    key_count: i32,
    kept_block_count: i32,
    compress_ratio: i32,
    nax_prefill_enabled: bool,
) -> bool {
    let Some(token_budget) = sparse_token_budget(query_count, kept_block_count, compress_ratio)
    else {
        return false;
    };
    if query_count > SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS {
        if nax_prefill_enabled {
            return key_count
                > token_budget.saturating_mul(IN_PLACE_SPARSE_PREFILL_NAX_BUDGET_MULTIPLE);
        }
        return key_count
            >= token_budget.saturating_mul(IN_PLACE_SPARSE_PREFILL_SCALAR_BUDGET_MULTIPLE);
    }
    if query_count == 1 {
        return key_count
            > token_budget.saturating_mul(IN_PLACE_SPARSE_SINGLE_ROW_DECODE_BUDGET_MULTIPLE);
    }
    key_count > token_budget
}

/// Declared Metal kernels for Qwen 4 / Flash-Next sparse decode, verify, and
/// prefill attention.
#[derive(Debug)]
pub struct SparseAttentionKernels {
    indexer_block_scores_direct: MlxMetalKernel,
    sparse_block_sdpa: MlxMetalKernel,
    sparse_block_sdpa_reduce: MlxMetalKernel,
    pub tree: super::sparse_attention_tree_kernels::SparseAttentionTreeKernel,
    pub paged: super::sparse_attention_paged_kernels::SparseAttentionPagedKernel,
    pub prefill: super::sparse_attention_prefill_kernels::SparseAttentionPrefillKernels,
    pub branch_and_bound: super::sparse_attention_branch_and_bound::QsaBranchAndBoundKernels,
    pub prefill_branch_and_bound:
        super::sparse_attention_prefill_bnb::QsaPrefillBranchAndBoundKernels,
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
    /// Declares all eight sparse-attention decode, paged, verify, and prefill Metal kernels.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            indexer_block_scores_direct: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_HYBRID_INDEXER_BLOCK_SCORES_DIRECT,
                &[],
            )?,
            sparse_block_sdpa: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_BLOCK_SDPA,
                &[],
            )?,
            sparse_block_sdpa_reduce: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_BLOCK_SDPA_REDUCE,
                &[],
            )?,
            tree: super::sparse_attention_tree_kernels::SparseAttentionTreeKernel::declare()?,
            paged: super::sparse_attention_paged_kernels::SparseAttentionPagedKernel::declare()?,
            prefill:
                super::sparse_attention_prefill_kernels::SparseAttentionPrefillKernels::declare()?,
            branch_and_bound:
                super::sparse_attention_branch_and_bound::QsaBranchAndBoundKernels::declare()?,
            prefill_branch_and_bound:
                super::sparse_attention_prefill_bnb::QsaPrefillBranchAndBoundKernels::declare()?,
        })
    }

    /// Routes convex branch-and-bound QSA block selection above the `64K`-token
    /// crossover to `branch_and_bound` (`Q <= 8` decode/verify) or
    /// `prefill_branch_and_bound` (`Q > 8` dual-ball prefill, issue #3589).
    pub fn select_branch_and_bound_topk_blocks(
        &self,
        runtime: &MlxRuntime,
        inputs: &super::sparse_attention_branch_and_bound::QsaBranchAndBoundInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let query_count = inputs.queries.shape().get(2).copied().unwrap_or(0);
        if query_count <= INDEXER_DIRECT_MAX_QUERY_ROWS {
            self.branch_and_bound
                .select_topk_blocks_above_crossover(runtime, inputs)
        } else {
            self.prefill_branch_and_bound
                .select_topk_blocks_above_crossover(runtime, inputs)
        }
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
        let scale_scalar = runtime.array_from_f32(&[inverse_sqrt_head_dimension], &[])?;
        let simd_groups_needed =
            (block_count + INDEXER_BLOCKS_PER_SIMDGROUP - 1) / INDEXER_BLOCKS_PER_SIMDGROUP;
        let rounded_simd_groups = ((simd_groups_needed + INDEXER_SIMDGROUPS_PER_THREADGROUP - 1)
            / INDEXER_SIMDGROUPS_PER_THREADGROUP)
            * INDEXER_SIMDGROUPS_PER_THREADGROUP;
        let query_tiles = (query_count + INDEXER_DIRECT_QUERY_TILE - 1) / INDEXER_DIRECT_QUERY_TILE;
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
            [SIMD_WIDTH, rounded_simd_groups, query_tiles],
            [SIMD_WIDTH, INDEXER_SIMDGROUPS_PER_THREADGROUP, 1],
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("H_IDX", head_count),
                integer_template_argument("D", head_dimension),
                integer_template_argument("NQ", query_count),
                integer_template_argument("BLOCKS_PER_SIMD", INDEXER_BLOCKS_PER_SIMDGROUP),
            ],
        )?;
        Ok(outputs.into_iter().next())
    }

    /// Executes in-place block-indexed sparse GQA SDPA over `key_slab` and
    /// `value_slab`, returning `[1, Q_HEADS, Q, D]` bfloat16, or `Ok(None)`
    /// when shapes/dtypes fall outside the proven contract. Routes `Q <= 16`
    /// to the 2-launch split-K decode kernel and `Q > 16` to the single-launch
    /// prefill kernel.
    pub fn sparse_block_sdpa(
        &self,
        runtime: &MlxRuntime,
        inputs: &SparseBlockSdpaInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let query_count = inputs.queries.shape().get(2).copied().unwrap_or(0);
        if query_count > SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS {
            return self.prefill.sparse_block_sdpa_prefill(runtime, inputs);
        }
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

    /// Executes branching-tree in-place block-indexed sparse GQA SDPA reading
    /// completed past blocks (`< past_complete_blocks`) directly from
    /// `key_slab`/`value_slab` and gating suffix tokens by `suffix_masks [Q, 5]`
    /// (#3778), sharing Launch 2 (`sparse_block_sdpa_reduce`).
    pub fn sparse_block_sdpa_tree(
        &self,
        runtime: &MlxRuntime,
        inputs: &super::sparse_attention_tree_kernels::TreeSparseBlockSdpaInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((partials, common, split_k)) = self.tree.launch_partials(runtime, inputs)? else {
            return Ok(None);
        };
        self.reduce_split_k_partials(runtime, partials, SdpaGeometry { common, split_k })
    }

    /// Executes paged block-indexed sparse GQA SDPA reading completed blocks
    /// from global `key_pool`/`value_pool` via `kept_physical_slots` and
    /// unfinished tail tokens from `tail_key_slab`/`tail_value_slab`, then
    /// reduces partials with the shared split-K reduction kernel.
    pub fn sparse_block_sdpa_paged(
        &self,
        runtime: &MlxRuntime,
        inputs: &super::sparse_attention_paged_kernels::PagedSparseBlockSdpaInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((partials, paged_geometry)) = self.paged.launch_partials(runtime, inputs)? else {
            return Ok(None);
        };
        self.reduce_split_k_partials(
            runtime,
            partials,
            SdpaGeometry {
                common: paged_geometry.common,
                split_k: paged_geometry.split_k,
            },
        )
    }

    fn reduce_split_k_partials(
        &self,
        runtime: &MlxRuntime,
        [partial_out, partial_m, partial_l]: [MlxArray; 3],
        geometry: SdpaGeometry,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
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
        let kept_u32 = ensure_uint32(runtime, inputs.kept_blocks)?;
        let scale_scalar = runtime.array_from_f32(&[inputs.attention_scale], &[])?;
        launch_split_k_sparse_sdpa_partials(
            runtime,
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
            &geometry.common,
            inputs.compress_ratio,
            geometry.split_k,
        )
    }

    fn launch_sparse_block_sdpa_reduce(
        &self,
        runtime: &MlxRuntime,
        partial_out: &MlxArray,
        partial_m: &MlxArray,
        partial_l: &MlxArray,
        geometry: &SdpaGeometry,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let common = &geometry.common;
        let reduced = runtime.apply_metal_kernel(
            &self.sparse_block_sdpa_reduce,
            &[partial_out, partial_m, partial_l],
            &[common.output_spec()],
            [SIMD_WIDTH, common.query_heads, common.query_count],
            [SIMD_WIDTH, 1, 1],
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("D", common.head_dimension),
                integer_template_argument("SPLIT_K", geometry.split_k),
            ],
        )?;
        Ok(reduced.into_iter().next())
    }
}

/// Shared bfloat16 rank/batch/dimension validation for both decode/verify (`Q <= 8`)
/// and M5 NAX prefill (`Q > 8`) sparse-attention indexer block-scoring kernels.
pub(super) fn validated_indexer_bf16_shapes(
    queries: &MlxArray,
    block_keys: &MlxArray,
) -> Option<(i32, i32, i32)> {
    let query_shape = queries.shape();
    let key_shape = block_keys.shape();
    let dtypes_and_ranks_ok = queries.dtype() == MlxDtype::BFloat16
        && block_keys.dtype() == MlxDtype::BFloat16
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
    (key_shape[3] == head_dimension && head_dimension > 0).then_some((
        head_count,
        query_count,
        head_dimension,
    ))
}

fn validated_indexer_block_geometry(
    queries: &MlxArray,
    block_keys: &MlxArray,
    complete_counts: &MlxArray,
    block_count: i32,
) -> Option<(i32, i32, i32)> {
    let (head_count, query_count, head_dimension) =
        validated_indexer_bf16_shapes(queries, block_keys)?;
    let dims_ok = complete_counts.dtype() == MlxDtype::Int32
        && complete_counts.shape() == [query_count]
        && (1..=8).contains(&head_count)
        && (1..=INDEXER_DIRECT_MAX_QUERY_ROWS).contains(&query_count)
        && head_dimension % SIMD_WIDTH == 0
        && block_count > 0
        && block_keys.shape()[2] >= block_count;
    dims_ok.then_some((head_count, query_count, head_dimension))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_in_place_sdpa_kernel(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    queries: &MlxArray,
    inputs: &SparseBlockSdpaInputs<'_>,
    common: &CommonSdpaGeometry,
    output_specs: &[MlxMetalKernelOutput],
    grid: [i32; 3],
    threadgroup: [i32; 3],
    extra_int_templates: &[(&'static str, i32)],
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    let kept_u32 = ensure_uint32(runtime, inputs.kept_blocks)?;
    let scale_scalar = runtime.array_from_f32(&[inputs.attention_scale], &[])?;
    let mut templates = Vec::with_capacity(4 + extra_int_templates.len());
    templates.push(dtype_template_argument("T", MlxDtype::BFloat16));
    templates.push(integer_template_argument("GQA_RATIO", common.gqa_ratio));
    templates.push(integer_template_argument("D", common.head_dimension));
    templates.push(integer_template_argument("COMPRESS", inputs.compress_ratio));
    for &(name, value) in extra_int_templates {
        templates.push(integer_template_argument(name, value));
    }
    Ok(runtime.apply_metal_kernel(
        kernel,
        &[
            queries,
            inputs.key_slab,
            inputs.value_slab,
            &kept_u32,
            inputs.query_ends,
            inputs.complete_counts,
            &scale_scalar,
        ],
        output_specs,
        grid,
        threadgroup,
        &templates,
    )?)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_split_k_sparse_sdpa_partials(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    arrays: &[&MlxArray],
    common: &CommonSdpaGeometry,
    compress_ratio: i32,
    split_k: i32,
) -> Result<[MlxArray; 3], MlxRuntimeError> {
    let partials = runtime.apply_metal_kernel(
        kernel,
        arrays,
        &split_k_partial_output_specs(common, split_k),
        split_k_grid(common, split_k),
        [SIMD_WIDTH, common.gqa_ratio, 1],
        &[
            dtype_template_argument("T", MlxDtype::BFloat16),
            integer_template_argument("GQA_RATIO", common.gqa_ratio),
            integer_template_argument("D", common.head_dimension),
            integer_template_argument("COMPRESS", compress_ratio),
            integer_template_argument("SPLIT_K", split_k),
        ],
    )?;
    partials
        .try_into()
        .map_err(|_| MlxRuntimeError::RuntimeOperation {
            operation: "launch sparse block SDPA partials",
            description: "expected 3 partial outputs from split-K sparse SDPA".to_owned(),
        })
}

pub(super) fn ensure_uint32(
    runtime: &MlxRuntime,
    array: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    if array.dtype() == MlxDtype::UInt32 {
        Ok(array.retain()?)
    } else {
        Ok(runtime.astype(array, MlxDtype::UInt32)?)
    }
}

pub(super) struct CommonSdpaGeometry {
    pub(super) query_heads: i32,
    pub(super) kv_heads: i32,
    pub(super) gqa_ratio: i32,
    pub(super) query_count: i32,
    pub(super) head_dimension: i32,
    pub(super) kept_block_count: i32,
}

impl CommonSdpaGeometry {
    pub(super) fn output_spec(&self) -> MlxMetalKernelOutput {
        MlxMetalKernelOutput::new(
            vec![1, self.query_heads, self.query_count, self.head_dimension],
            MlxDtype::BFloat16,
        )
    }
}

struct SdpaGeometry {
    common: CommonSdpaGeometry,
    split_k: i32,
}

fn core_sdpa_dtypes_and_ranks_ok(
    queries: &MlxArray,
    key_slab: &MlxArray,
    value_slab: &MlxArray,
    kept_blocks: &MlxArray,
) -> bool {
    let query_shape = queries.shape();
    let key_shape = key_slab.shape();
    let kept_shape = kept_blocks.shape();
    let dtypes_ok = queries.dtype() == MlxDtype::BFloat16
        && key_slab.dtype() == MlxDtype::BFloat16
        && value_slab.dtype() == MlxDtype::BFloat16
        && matches!(kept_blocks.dtype(), MlxDtype::UInt32 | MlxDtype::Int32);
    let ranks_ok = query_shape.len() == 4
        && key_shape.len() == 4
        && value_slab.shape() == key_shape
        && kept_shape.len() == 3
        && query_shape[0] == 1
        && key_shape[0] == 1
        && kept_shape[0] == 1;
    dtypes_ok && ranks_ok
}

pub(super) fn validated_sdpa_core_geometry(
    (queries, key_slab, value_slab, kept_blocks): (&MlxArray, &MlxArray, &MlxArray, &MlxArray),
    compress_ratio: i32,
) -> Option<CommonSdpaGeometry> {
    if !core_sdpa_dtypes_and_ranks_ok(queries, key_slab, value_slab, kept_blocks) {
        return None;
    }
    let query_shape = queries.shape();
    let key_shape = key_slab.shape();
    let kept_shape = kept_blocks.shape();
    let (query_heads, query_count, head_dimension) =
        (query_shape[1], query_shape[2], query_shape[3]);
    let kv_heads = key_shape[1];
    let kept_block_count = kept_shape[2];
    let dimensions_valid = query_count > 0
        && kv_heads > 0
        && query_heads > 0
        && query_heads % kv_heads == 0
        && head_dimension > 0
        && head_dimension % SIMD_WIDTH == 0
        && key_shape[2] > 0
        && key_shape[3] == head_dimension
        && kept_shape[1] == query_count
        && kept_block_count > 0
        && compress_ratio > 0;
    dimensions_valid.then_some(CommonSdpaGeometry {
        query_heads,
        kv_heads,
        gqa_ratio: query_heads / kv_heads,
        query_count,
        head_dimension,
        kept_block_count,
    })
}

pub(super) fn validated_common_sdpa_geometry(
    inputs: &SparseBlockSdpaInputs<'_>,
) -> Option<CommonSdpaGeometry> {
    let common = validated_sdpa_core_geometry(
        (
            inputs.queries,
            inputs.key_slab,
            inputs.value_slab,
            inputs.kept_blocks,
        ),
        inputs.compress_ratio,
    )?;
    let extra_ok = inputs.query_ends.dtype() == MlxDtype::Int32
        && inputs.complete_counts.dtype() == MlxDtype::Int32
        && inputs.query_ends.shape() == [common.query_count]
        && inputs.complete_counts.shape() == [common.query_count];
    extra_ok.then_some(common)
}

pub(super) fn split_k_partial_output_specs(
    common: &CommonSdpaGeometry,
    split_k: i32,
) -> [MlxMetalKernelOutput; 3] {
    [
        MlxMetalKernelOutput::new(
            vec![
                common.query_count,
                common.query_heads,
                split_k,
                common.head_dimension,
            ],
            MlxDtype::Float32,
        ),
        MlxMetalKernelOutput::new(
            vec![common.query_count, common.query_heads, split_k],
            MlxDtype::Float32,
        ),
        MlxMetalKernelOutput::new(
            vec![common.query_count, common.query_heads, split_k],
            MlxDtype::Float32,
        ),
    ]
}

/// Thread grid for Launch 1 split-K sparse SDPA (contiguous and paged):
/// with threadgroup `[SIMD_WIDTH, gqa_ratio, 1]`, threadgroup grid coordinates
/// map to `(grid.x = query_index, grid.y = kv_head, grid.z = split_index)` so
/// multi-row verification queries share L2/SLC on overlapping kept blocks.
pub(super) fn split_k_grid(common: &CommonSdpaGeometry, split_k: i32) -> [i32; 3] {
    [
        SIMD_WIDTH * common.query_count,
        common.gqa_ratio * common.kv_heads,
        split_k,
    ]
}

/// Chooses the split-K partition count for sparse decode/verify SDPA.
///
/// Narrow decode windows (`Q <= 2`) only spawn `kv_heads * Q = 2..4` query
/// groups, so `WIDE_KEPT_SPLIT_K = 32` doubles GPU occupancy at large kept
/// budgets (`>= 128` blocks, e.g. 512 kept blocks in Qwen 4 16K+ decode).
/// Wider verification windows (`Q >= 3`) already saturate GPU cores at
/// `DEFAULT_SPLIT_K = 16`, avoiding extra reduction traffic.
pub(super) fn split_k_for_kept_blocks(kept_block_count: i32, query_count: i32) -> i32 {
    if query_count <= 2 && kept_block_count >= WIDE_KEPT_SPLIT_K * 4 {
        WIDE_KEPT_SPLIT_K
    } else if kept_block_count >= DEFAULT_SPLIT_K * 2 {
        DEFAULT_SPLIT_K
    } else {
        SMALL_KEPT_SPLIT_K
    }
}

pub(super) fn split_k_if_within_decode_sram_budget(
    common: &CommonSdpaGeometry,
    compress_ratio: i32,
) -> Option<i32> {
    // Threadgroup size is `32 * gqa_ratio` (<= 1024) and double-buffered tile
    // SRAM (`8 * COMPRESS * D`: 2 K tiles + 2 V tiles in bf16/fp16) <= 16 KB.
    let tile_sram_bytes = 8_i64
        .saturating_mul(i64::from(compress_ratio))
        .saturating_mul(i64::from(common.head_dimension));
    if common.query_count > SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS
        || common.gqa_ratio > 1024 / SIMD_WIDTH
        || tile_sram_bytes > 16_384
    {
        return None;
    }
    Some(split_k_for_kept_blocks(
        common.kept_block_count,
        common.query_count,
    ))
}

fn validated_sdpa_geometry(inputs: &SparseBlockSdpaInputs<'_>) -> Option<SdpaGeometry> {
    let common = validated_common_sdpa_geometry(inputs)?;
    let split_k = split_k_if_within_decode_sram_budget(&common, inputs.compress_ratio)?;
    Some(SdpaGeometry { common, split_k })
}

#[cfg(test)]
#[path = "sparse_attention_kernels_tests.rs"]
mod sparse_attention_kernels_tests;
