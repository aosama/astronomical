//! Launcher and geometry validation for the paged block-indexed sparse GQA SDPA
//! Metal kernel (`astro_family_qwen4_flash_next_sparse_block_sdpa_paged`, Design 2, #3076).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{
    dtype as dtype_template_argument, integer as integer_template_argument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PAGED;

use super::sparse_attention_kernels::{
    CommonSdpaGeometry, SIMD_WIDTH, SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS, ensure_uint32,
    split_k_for_kept_blocks, split_k_grid, split_k_partial_output_specs,
};

/// Sentinel slot ID written into `kept_physical_slots` for an entry that must
/// be skipped (matching `block_id >= complete_count` in the contiguous kernel).
pub const PAGED_SDPA_SKIP_PHYSICAL_SLOT: u32 = u32::MAX;

/// Validated inputs for one paged block-indexed sparse GQA SDPA launch.
pub struct PagedSparseBlockSdpaInputs<'a> {
    /// `[1, Q_HEADS, Q, D]` bfloat16 rotated queries.
    pub queries: &'a MlxArray,
    /// `[POOL_SLOTS, KV_HEADS, COMPRESS, D]` bfloat16 global key pool.
    pub key_pool: &'a MlxArray,
    /// `[POOL_SLOTS, KV_HEADS, COMPRESS, D]` bfloat16 global value pool.
    pub value_pool: &'a MlxArray,
    /// `[1, KV_HEADS, TAIL_CAP, D]` bfloat16 unfinished tail keys.
    pub tail_key_slab: &'a MlxArray,
    /// `[1, KV_HEADS, TAIL_CAP, D]` bfloat16 unfinished tail values.
    pub tail_value_slab: &'a MlxArray,
    /// `[1, Q, KEPT]` uint32 physical slot IDs inside `key_pool`/`value_pool`.
    pub kept_physical_slots: &'a MlxArray,
    /// `[Q]` int32 valid tail token count (`0..=COMPRESS`) per query row.
    pub tail_counts: &'a MlxArray,
    /// `[Q]` int32 starting token offset inside `tail_key_slab` per query row.
    pub tail_offsets: &'a MlxArray,
    pub attention_scale: f32,
}

/// Validated geometry for a paged split-K launch.
pub(super) struct PagedSdpaGeometry {
    pub(super) common: CommonSdpaGeometry,
    pub(super) compress_ratio: i32,
    pub(super) split_k: i32,
}

/// Declared paged sparse SDPA Launch 1 kernel (shares Launch 2 reduction with
/// `SparseAttentionKernels`).
#[derive(Debug)]
pub struct SparseAttentionPagedKernel {
    sparse_block_sdpa_paged: MlxMetalKernel,
}

impl SparseAttentionPagedKernel {
    /// Declares the paged split-K sparse block SDPA Metal kernel.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            sparse_block_sdpa_paged: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PAGED,
                &[],
            )?,
        })
    }

    /// Launches Launch 1 (`partial_out`, `partial_m`, `partial_l`) for paged
    /// sparse GQA SDPA, returning `Ok(None)` when preconditions are not met.
    pub(super) fn launch_partials(
        &self,
        runtime: &MlxRuntime,
        inputs: &PagedSparseBlockSdpaInputs<'_>,
    ) -> Result<Option<([MlxArray; 3], PagedSdpaGeometry)>, MlxRuntimeError> {
        let Some(geometry) = validated_paged_sdpa_geometry(inputs) else {
            return Ok(None);
        };
        let kept_u32 = ensure_uint32(runtime, inputs.kept_physical_slots)?;
        let scale_scalar = runtime.full(&[], inputs.attention_scale, MlxDtype::Float32)?;
        let common = &geometry.common;
        let partials = runtime.apply_metal_kernel(
            &self.sparse_block_sdpa_paged,
            &[
                inputs.queries,
                inputs.key_pool,
                inputs.value_pool,
                inputs.tail_key_slab,
                inputs.tail_value_slab,
                &kept_u32,
                inputs.tail_counts,
                inputs.tail_offsets,
                &scale_scalar,
            ],
            &split_k_partial_output_specs(common, geometry.split_k),
            split_k_grid(common, geometry.split_k),
            [SIMD_WIDTH, common.gqa_ratio, 1],
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("GQA_RATIO", common.gqa_ratio),
                integer_template_argument("D", common.head_dimension),
                integer_template_argument("COMPRESS", geometry.compress_ratio),
                integer_template_argument("SPLIT_K", geometry.split_k),
            ],
        )?;
        let partial_triplet: [MlxArray; 3] =
            partials
                .try_into()
                .map_err(|_| MlxRuntimeError::RuntimeOperation {
                    operation: "launch paged sparse block SDPA partials",
                    description: "expected 3 partial outputs from sparse_block_sdpa_paged"
                        .to_owned(),
                })?;
        Ok(Some((partial_triplet, geometry)))
    }
}

fn paged_dtypes_match(inputs: &PagedSparseBlockSdpaInputs<'_>) -> bool {
    inputs.queries.dtype() == MlxDtype::BFloat16
        && inputs.key_pool.dtype() == MlxDtype::BFloat16
        && inputs.value_pool.dtype() == MlxDtype::BFloat16
        && inputs.tail_key_slab.dtype() == MlxDtype::BFloat16
        && inputs.tail_value_slab.dtype() == MlxDtype::BFloat16
        && matches!(
            inputs.kept_physical_slots.dtype(),
            MlxDtype::UInt32 | MlxDtype::Int32
        )
        && inputs.tail_counts.dtype() == MlxDtype::Int32
        && inputs.tail_offsets.dtype() == MlxDtype::Int32
}

fn paged_ranks_match(inputs: &PagedSparseBlockSdpaInputs<'_>) -> bool {
    let query_shape = inputs.queries.shape();
    let pool_shape = inputs.key_pool.shape();
    let tail_shape = inputs.tail_key_slab.shape();
    let kept_shape = inputs.kept_physical_slots.shape();
    query_shape.len() == 4
        && pool_shape.len() == 4
        && inputs.value_pool.shape() == pool_shape
        && tail_shape.len() == 4
        && inputs.tail_value_slab.shape() == tail_shape
        && kept_shape.len() == 3
        && query_shape.first().copied() == Some(1)
        && tail_shape.first().copied() == Some(1)
        && kept_shape.first().copied() == Some(1)
}

fn paged_head_geometry_valid(
    query_heads: i32,
    kv_heads: i32,
    head_dimension: i32,
    compress_ratio: i32,
) -> Option<i32> {
    if kv_heads <= 0
        || query_heads <= 0
        || query_heads % kv_heads != 0
        || head_dimension <= 0
        || head_dimension % SIMD_WIDTH != 0
        || compress_ratio <= 0
    {
        return None;
    }
    let gqa_ratio = query_heads / kv_heads;
    let tile_sram_bytes = 4_i64
        .saturating_mul(i64::from(compress_ratio))
        .saturating_mul(i64::from(head_dimension));
    (gqa_ratio <= 1024 / SIMD_WIDTH && tile_sram_bytes <= 16_384).then_some(gqa_ratio)
}

fn paged_slab_dimensions_match(
    inputs: &PagedSparseBlockSdpaInputs<'_>,
    query_count: i32,
    kv_heads: i32,
    head_dimension: i32,
) -> bool {
    let pool_shape = inputs.key_pool.shape();
    let tail_shape = inputs.tail_key_slab.shape();
    let kept_shape = inputs.kept_physical_slots.shape();
    (1..=SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS).contains(&query_count)
        && pool_shape[0] > 0
        && pool_shape[3] == head_dimension
        && tail_shape[1] == kv_heads
        && tail_shape[2] > 0
        && tail_shape[3] == head_dimension
        && kept_shape[1] == query_count
        && kept_shape[2] > 0
        && inputs.tail_counts.shape() == [query_count]
        && inputs.tail_offsets.shape() == [query_count]
}

fn validated_paged_sdpa_geometry(
    inputs: &PagedSparseBlockSdpaInputs<'_>,
) -> Option<PagedSdpaGeometry> {
    if !paged_dtypes_match(inputs) || !paged_ranks_match(inputs) {
        return None;
    }
    let query_shape = inputs.queries.shape();
    let pool_shape = inputs.key_pool.shape();
    let (query_heads, query_count, head_dimension) =
        (query_shape[1], query_shape[2], query_shape[3]);
    let (kv_heads, compress_ratio) = (pool_shape[1], pool_shape[2]);
    let gqa_ratio =
        paged_head_geometry_valid(query_heads, kv_heads, head_dimension, compress_ratio)?;
    if !paged_slab_dimensions_match(inputs, query_count, kv_heads, head_dimension) {
        return None;
    }
    let kept_block_count = inputs.kept_physical_slots.shape()[2];
    let split_k = split_k_for_kept_blocks(kept_block_count, query_count);
    Some(PagedSdpaGeometry {
        common: CommonSdpaGeometry {
            query_heads,
            kv_heads,
            gqa_ratio,
            query_count,
            head_dimension,
            kept_block_count,
        },
        compress_ratio,
        split_k,
    })
}
