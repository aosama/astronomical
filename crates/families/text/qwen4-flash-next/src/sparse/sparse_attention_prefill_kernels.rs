//! Prefill-scale (`Q > 16`) and top-K block-selection Metal kernels for
//! Qwen 4 / Flash-Next long-context sparse attention (issues #3068, #3101):
//!
//! 1. `topk_block_indices`: exact single-launch 11+11+10-bit radix-select
//!    top-K selector replacing MLX's full-row `argpartition_axis` for all
//!    `Q >= 1` (`TG = 1024` register-cached for `Q <= 8`, `TG = 256` for
//!    `Q > 8`, with parallel SIMD reverse prefix scan, early exit, and
//!    zero-atomic SIMD prefix-scan ascending emit, #3175). 12-round
//!    `mlx-performance-profiler` verdicts (`qwen4-kernel-verdicts`) proved
//!    `-81.5%` to `-84.6%` GPU span at `Q = 1` (`16K–115K`), `-84.5%` to
//!    `-87.2%` at `Q = 3`, and `-82.6%` to `-91.7%` at `Q = 512`.
//! 2. `sparse_block_sdpa_prefill`: single-launch, zero-SRAM in-place
//!    block-indexed sparse GQA SDPA reading `key_slab` and `value_slab` via
//!    `kept_blocks` with coalesced `vec<T, 4>` loads, per-block `fast::exp2`
//!    online softmax, and multi-head register reuse (`HEADS_PER_SIMD`).
//! 3. `sparse_block_sdpa_prefill_nax`: M5 NAX matrix-unit sparse prefill SDPA
//!    (`Q_TILE = 4`, `TILE_KEYS = 32`, `GQA_RATIO = 8`, `D = 256`, `COMPRESS = 4`)
//!    that deduplicates `kept_blocks` across 4 consecutive queries in an SRAM
//!    hash union, partitions into 3 pair buckets so idle pairs skip `matmul2d`,
//!    and shares every K/V block load across all 8 GQA heads and overlapping
//!    queries (load-time GPU-proven, falling back to `sparse_block_sdpa_prefill`
//!    on non-M5 GPUs or unsupported geometries).
//! 4. `indexer_block_scores_prefill_nax`: M5 NAX matrix-unit fused prefill
//!    indexer block scorer (`Q > 8`, `32 x 32` per `execution_simdgroup`, exact
//!    BF16 -> FP32 NAX accumulation) that eliminates float32 query/key casts,
//!    the transient `[1, H_IDX, Q, B]` float32 product buffer (`150.9 MiB` at
//!    16K context), and the second scoring pass (`456.2 us/layer`, `5.4x`
//!    faster than the `2.48 ms` float32 path at 16K context, load-time GPU-proven).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_INDEXER_BLOCK_SCORES_PREFILL_NAX,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PREFILL,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PREFILL_NAX,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_TOPK_BLOCK_INDICES,
};

use super::sparse_attention_kernels::{
    CommonSdpaGeometry, INDEXER_DIRECT_MAX_QUERY_ROWS, SparseBlockSdpaInputs,
    launch_in_place_sdpa_kernel, validated_common_sdpa_geometry, validated_indexer_bf16_shapes,
};

const SIMD_WIDTH: i32 = 32;
const TOPK_WIDE_Q_THREADS: i32 = 256;
const TOPK_SMALL_Q_THREADS: i32 = 1024;
/// Maximum query rows routed to the 1024-thread register-cached radix top-K
/// specialization (`Q = 1..=8` decode/verify windows, #3175).
const TOPK_SMALL_Q_MAX_ROWS: i32 = 8;
/// Minimum query rows routed to `topk_block_indices` (`Q >= 1` after the
/// `TG = 1024` parallel-SIMD-scan upgrade eliminates the `Q = 1` fallback to
/// MLX's `argpartition_axis`, issue #3101).
pub const TOPK_RADIX_MIN_QUERY_ROWS: i32 = 1;
/// Default number of GQA query heads processed per simdgroup so each coalesced
/// K/V load is reused across multiple query heads directly in registers.
/// `mlx-performance-profiler` at `Q=512, D=256, GQA=8` proved `HEADS_PER_SIMD=2`
/// beats both `1` (`6.05 ms` vs `9.90 ms` at `K=115,200`) and `4` (`7.18 ms`),
/// delivering `12.01x` over dense masked SDPA (`72.67 ms`) and crossing dense
/// at `K=10,240` (`5.73 ms` vs `6.15 ms`, `1.07x`).
pub const DEFAULT_PREFILL_SDPA_HEADS_PER_SIMD: i32 = 2;
const MAX_PREFILL_SDPA_HEADS_PER_SIMD: i32 = 4;
const NAX_SUPPORTED_GQA_RATIO: i32 = 8;
const NAX_SUPPORTED_HEAD_DIMENSION: i32 = 256;
const NAX_SUPPORTED_COMPRESS_RATIO: i32 = 4;
const NAX_MAX_KEPT_BLOCKS_PER_QUERY: i32 = 512;
/// Default M5 NAX sparse prefill query tile (`Q_TILE`) and staged key tile (`TILE_KEYS`).
pub const DEFAULT_NAX_PREFILL_Q_TILE: i32 = 4;
pub const DEFAULT_NAX_PREFILL_TILE_KEYS: i32 = 32;
/// Default M5 NAX prefill indexer block-scoring tile dimensions (`32 x 32` per simdgroup).
pub const DEFAULT_NAX_INDEXER_Q_TILE: i32 = 32;
pub const DEFAULT_NAX_INDEXER_B_TILE: i32 = 32;

/// Validated inputs for one M5 NAX fused prefill indexer block-scoring launch.
pub struct PrefillIndexerBlockScoreInputs<'a> {
    pub queries: &'a MlxArray,
    pub block_keys: &'a MlxArray,
    pub complete_counts: &'a MlxArray,
    pub block_count: i32,
    pub inverse_sqrt_head_dimension: f32,
}

/// Declared Metal kernels for Qwen 4 / Flash-Next sparse prefill and top-K.
#[derive(Debug)]
pub struct SparseAttentionPrefillKernels {
    topk_block_indices: MlxMetalKernel,
    sparse_block_sdpa_prefill: MlxMetalKernel,
    sparse_block_sdpa_prefill_nax: MlxMetalKernel,
    indexer_block_scores_prefill_nax: MlxMetalKernel,
    nax_prefill_enabled: bool,
    nax_indexer_enabled: bool,
}

impl SparseAttentionPrefillKernels {
    /// Declares all prefill/top-K sparse-attention Metal kernels.
    /// The M5 NAX kernels start disabled until startup GPU proofs pass on the
    /// active GPU (non-M5 GPUs keep their scalar/composed fallbacks).
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            topk_block_indices: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_TOPK_BLOCK_INDICES,
                &[],
            )?,
            sparse_block_sdpa_prefill: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PREFILL,
                &[],
            )?,
            sparse_block_sdpa_prefill_nax: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PREFILL_NAX,
                &[],
            )?,
            indexer_block_scores_prefill_nax: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_INDEXER_BLOCK_SCORES_PREFILL_NAX,
                &[],
            )?,
            nax_prefill_enabled: false,
            nax_indexer_enabled: false,
        })
    }

    /// Enables or disables the M5 NAX sparse prefill SDPA kernel (set by the
    /// startup GPU probe and toggled by paired A/B profiler benchmarks).
    pub fn set_nax_prefill_enabled(&mut self, enabled: bool) {
        self.nax_prefill_enabled = enabled;
    }

    /// Whether the M5 NAX sparse prefill SDPA kernel is currently active.
    #[must_use]
    pub const fn is_nax_prefill_enabled(&self) -> bool {
        self.nax_prefill_enabled
    }

    /// Enables or disables the M5 NAX fused prefill indexer block-scoring kernel
    /// (set by the startup GPU probe and toggled by paired A/B profiler benchmarks).
    pub fn set_nax_indexer_enabled(&mut self, enabled: bool) {
        self.nax_indexer_enabled = enabled;
    }

    /// Whether the M5 NAX fused prefill indexer block-scoring kernel is active.
    #[must_use]
    pub const fn is_nax_indexer_enabled(&self) -> bool {
        self.nax_indexer_enabled
    }

    /// True when the M5 NAX fused prefill indexer kernel is enabled and handles
    /// `queries` (`[1, H_IDX, Q, D]`) and `block_keys` (`[1, 1, B_CAP, D]`),
    /// allowing the caller to skip allocating `block_keys_f32_transposed`.
    #[must_use]
    pub fn can_score_indexer_blocks_prefill_nax(
        &self,
        queries: &MlxArray,
        block_keys: &MlxArray,
    ) -> bool {
        self.nax_indexer_enabled && validated_nax_indexer_shapes(queries, block_keys).is_some()
    }

    /// Computes `[1, Q, B]` float32 masked indexer block scores directly from
    /// bfloat16 `queries` and `block_keys` on M5 NAX matrix units when enabled,
    /// returning `Ok(None)` when disabled or outside the proven contract.
    pub fn indexer_block_scores_prefill_nax(
        &self,
        runtime: &MlxRuntime,
        inputs: &PrefillIndexerBlockScoreInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !self.nax_indexer_enabled {
            return Ok(None);
        }
        self.indexer_block_scores_prefill_nax_with_tile(
            runtime,
            inputs,
            (DEFAULT_NAX_INDEXER_Q_TILE, DEFAULT_NAX_INDEXER_B_TILE),
        )
    }

    /// Launches the M5 NAX prefill indexer block-scoring kernel with an explicit
    /// `(q_tile, b_tile)` schedule (used by startup proofs and schedule races).
    pub fn indexer_block_scores_prefill_nax_with_tile(
        &self,
        runtime: &MlxRuntime,
        inputs: &PrefillIndexerBlockScoreInputs<'_>,
        (q_tile, b_tile): (i32, i32),
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((head_count, query_count, head_dimension)) =
            validated_nax_indexer_geometry(inputs, (q_tile, b_tile))
        else {
            return Ok(None);
        };
        let dims = runtime.array_from_i32(&[query_count, inputs.block_count], &[2])?;
        let scale_scalar =
            runtime.full(&[], inputs.inverse_sqrt_head_dimension, MlxDtype::Float32)?;
        let block_tiles = (inputs.block_count + b_tile - 1) / b_tile;
        let query_tiles = (query_count + q_tile - 1) / q_tile;
        let outputs = runtime.apply_metal_kernel(
            &self.indexer_block_scores_prefill_nax,
            &[
                inputs.queries,
                inputs.block_keys,
                inputs.complete_counts,
                &dims,
                &scale_scalar,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, query_count, inputs.block_count],
                MlxDtype::Float32,
            )],
            [block_tiles * SIMD_WIDTH, query_tiles, 1],
            [SIMD_WIDTH, 1, 1],
            &[
                metal_kernel_template::dtype("T", MlxDtype::BFloat16),
                metal_kernel_template::integer("H_IDX", head_count),
                metal_kernel_template::integer("D", head_dimension),
                metal_kernel_template::integer("Q_TILE", q_tile),
                metal_kernel_template::integer("B_TILE", b_tile),
            ],
        )?;
        Ok(outputs.into_iter().next())
    }

    /// Selects the exact `kept_block_count` highest-scoring block indices per
    /// query row from `[1, Q, B]` float32 `scores` in one launch using
    /// 11+11+10-bit radix selection, returning `[1, Q, kept_block_count]` uint32.
    pub fn topk_block_indices(
        &self,
        runtime: &MlxRuntime,
        scores: &MlxArray,
        kept_block_count: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let shape = scores.shape();
        if scores.dtype() != MlxDtype::Float32
            || shape.len() != 3
            || shape[0] != 1
            || shape[1] < TOPK_RADIX_MIN_QUERY_ROWS
            || kept_block_count <= 0
            || shape[2] <= kept_block_count
        {
            return Ok(None);
        }
        let query_count = shape[1];
        let block_count = shape[2];
        let threadgroup_size = if query_count <= TOPK_SMALL_Q_MAX_ROWS {
            TOPK_SMALL_Q_THREADS
        } else {
            TOPK_WIDE_Q_THREADS
        };
        let block_count_array = runtime.array_from_i32(&[block_count], &[1])?;
        let outputs = runtime.apply_metal_kernel(
            &self.topk_block_indices,
            &[scores, &block_count_array],
            &[MlxMetalKernelOutput::new(
                vec![1, query_count, kept_block_count],
                MlxDtype::UInt32,
            )],
            [threadgroup_size, query_count, 1],
            [threadgroup_size, 1, 1],
            &[
                metal_kernel_template::integer("KEPT", kept_block_count),
                metal_kernel_template::integer("TG", threadgroup_size),
            ],
        )?;
        Ok(outputs.into_iter().next())
    }

    /// Executes single-launch in-place block-indexed sparse GQA SDPA for
    /// prefill (`Q > 16`), preferring the M5 NAX matrix-unit kernel when
    /// proven on this GPU and falling back to the scalar `HEADS_PER_SIMD` kernel.
    pub fn sparse_block_sdpa_prefill(
        &self,
        runtime: &MlxRuntime,
        inputs: &SparseBlockSdpaInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if self.nax_prefill_enabled
            && let Some(nax_output) = self.sparse_block_sdpa_prefill_nax_with_schedule(
                runtime,
                inputs,
                DEFAULT_NAX_PREFILL_Q_TILE,
                DEFAULT_NAX_PREFILL_TILE_KEYS,
            )?
        {
            return Ok(Some(nax_output));
        }
        self.sparse_block_sdpa_prefill_with_heads_per_simd(
            runtime,
            inputs,
            DEFAULT_PREFILL_SDPA_HEADS_PER_SIMD,
        )
    }

    /// Executes the M5 NAX matrix-unit block-indexed sparse GQA SDPA kernel
    /// with the `(Q_TILE = 4, TILE_KEYS = 32)` schedule. Returns `Ok(None)` if
    /// inputs fall outside the NAX contract.
    pub fn sparse_block_sdpa_prefill_nax_with_schedule(
        &self,
        runtime: &MlxRuntime,
        inputs: &SparseBlockSdpaInputs<'_>,
        q_tile: i32,
        tile_keys: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some(common) = validated_nax_prefill_geometry(inputs, q_tile, tile_keys) else {
            return Ok(None);
        };
        let packed_queries = pack_queries_for_nax(runtime, inputs.queries, &common, q_tile)?;
        let thread_count = (q_tile / 2) * 64;
        let query_tile_count = (common.query_count + q_tile - 1) / q_tile;
        let outputs = launch_in_place_sdpa_kernel(
            runtime,
            &self.sparse_block_sdpa_prefill_nax,
            &packed_queries,
            inputs,
            &common,
            &[common.output_spec()],
            [thread_count, query_tile_count, common.kv_heads],
            [thread_count, 1, 1],
            &[("Q_TILE", q_tile), ("TILE_KEYS", tile_keys)],
        )?;
        Ok(outputs.into_iter().next())
    }

    /// Executes single-launch in-place block-indexed sparse GQA SDPA with an
    /// explicit `heads_per_simd` (`1`, `2`, or `4`, clamped to a divisor of `gqa_ratio`).
    pub fn sparse_block_sdpa_prefill_with_heads_per_simd(
        &self,
        runtime: &MlxRuntime,
        inputs: &SparseBlockSdpaInputs<'_>,
        requested_heads_per_simd: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((common, heads_per_simd)) =
            validated_prefill_sdpa_geometry(inputs, requested_heads_per_simd)
        else {
            return Ok(None);
        };
        let simdgroups_per_kv_head = common.gqa_ratio / heads_per_simd;
        let outputs = launch_in_place_sdpa_kernel(
            runtime,
            &self.sparse_block_sdpa_prefill,
            inputs.queries,
            inputs,
            &common,
            &[common.output_spec()],
            [
                SIMD_WIDTH,
                simdgroups_per_kv_head * common.kv_heads,
                common.query_count,
            ],
            [SIMD_WIDTH, simdgroups_per_kv_head, 1],
            &[("HEADS_PER_SIMD", heads_per_simd)],
        )?;
        Ok(outputs.into_iter().next())
    }
}

fn validated_prefill_sdpa_geometry(
    inputs: &SparseBlockSdpaInputs<'_>,
    requested_heads_per_simd: i32,
) -> Option<(CommonSdpaGeometry, i32)> {
    let common = validated_common_sdpa_geometry(inputs)?;
    let heads_per_simd = select_fitting_heads_per_simd(requested_heads_per_simd, common.gqa_ratio);
    let simdgroups_per_kv_head = common.gqa_ratio / heads_per_simd;
    if simdgroups_per_kv_head * SIMD_WIDTH > 1024 {
        return None;
    }
    Some((common, heads_per_simd))
}

fn validated_nax_prefill_geometry(
    inputs: &SparseBlockSdpaInputs<'_>,
    q_tile: i32,
    tile_keys: i32,
) -> Option<CommonSdpaGeometry> {
    let common = validated_common_sdpa_geometry(inputs)?;
    let supported_schedule =
        (q_tile, tile_keys) == (DEFAULT_NAX_PREFILL_Q_TILE, DEFAULT_NAX_PREFILL_TILE_KEYS);
    let supported_shape = common.gqa_ratio == NAX_SUPPORTED_GQA_RATIO
        && common.head_dimension == NAX_SUPPORTED_HEAD_DIMENSION
        && inputs.compress_ratio == NAX_SUPPORTED_COMPRESS_RATIO
        && common.kept_block_count <= NAX_MAX_KEPT_BLOCKS_PER_QUERY;
    (supported_schedule && supported_shape).then_some(common)
}

/// Packs `[1, Q_HEADS, Q, D]` into `[1, KV_HEADS, padded_q * GQA_RATIO, D]` so
/// each `Q_TILE` group of consecutive queries forms contiguous 16-row NAX tiles
/// in device memory with zero SRAM reserved for queries.
fn pack_queries_for_nax(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    common: &CommonSdpaGeometry,
    q_tile: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let reshaped = runtime.reshape(
        queries,
        &[
            common.kv_heads,
            common.gqa_ratio,
            common.query_count,
            common.head_dimension,
        ],
    )?;
    let transposed = runtime.transpose_axes(&reshaped, &[0, 2, 1, 3])?;
    let remainder = common.query_count % q_tile;
    let padded = if remainder == 0 {
        transposed
    } else {
        let padding_rows = q_tile - remainder;
        let zeros = runtime.zeros(
            &[
                common.kv_heads,
                padding_rows,
                common.gqa_ratio,
                common.head_dimension,
            ],
            MlxDtype::BFloat16,
        )?;
        runtime.concatenate_axis(&[&transposed, &zeros], 1)?
    };
    let padded_query_count = padded.shape()[1];
    Ok(runtime.reshape(
        &padded,
        &[
            1,
            common.kv_heads,
            padded_query_count * common.gqa_ratio,
            common.head_dimension,
        ],
    )?)
}

fn validated_nax_indexer_shapes(
    queries: &MlxArray,
    block_keys: &MlxArray,
) -> Option<(i32, i32, i32)> {
    let (head_count, query_count, head_dimension) =
        validated_indexer_bf16_shapes(queries, block_keys)?;
    let supported_geometry = (1..=8).contains(&head_count)
        && query_count > INDEXER_DIRECT_MAX_QUERY_ROWS
        && matches!(head_dimension, 64 | 128);
    supported_geometry.then_some((head_count, query_count, head_dimension))
}

fn validated_nax_indexer_geometry(
    inputs: &PrefillIndexerBlockScoreInputs<'_>,
    (q_tile, b_tile): (i32, i32),
) -> Option<(i32, i32, i32)> {
    let (head_count, query_count, head_dimension) =
        validated_nax_indexer_shapes(inputs.queries, inputs.block_keys)?;
    // Keep Q_TILE <= 32 so every query row in the tile maps 1:1 to a simdgroup lane.
    let supported_tile = matches!((q_tile, b_tile), (32, 32) | (16, 32));
    let complete_counts_ok = inputs.complete_counts.dtype() == MlxDtype::Int32
        && inputs.complete_counts.shape() == [query_count]
        && inputs.block_count > 0
        && inputs.block_keys.shape()[2] >= inputs.block_count;
    (supported_tile && complete_counts_ok).then_some((head_count, query_count, head_dimension))
}

fn select_fitting_heads_per_simd(requested_heads_per_simd: i32, gqa_ratio: i32) -> i32 {
    let clamped = requested_heads_per_simd.clamp(1, MAX_PREFILL_SDPA_HEADS_PER_SIMD);
    for candidate in [4, 2, 1] {
        if candidate <= clamped && gqa_ratio % candidate == 0 {
            return candidate;
        }
    }
    1
}

#[cfg(test)]
#[path = "sparse_attention_prefill_kernels_tests.rs"]
mod sparse_attention_prefill_kernels_tests;
