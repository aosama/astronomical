//! Prefill-scale (`Q > 16`) and top-K block-selection Metal kernels for
//! Qwen 4 / Flash-Next long-context sparse attention (issues #3068, #3101):
//!
//! 1. `topk_block_indices`: exact single-launch 11+11+10-bit radix-select
//!    top-K selector replacing MLX's full-row `argpartition_axis` for all
//!    `Q >= 1` (`TG = 1024` register-cached for `Q <= 4`, `TG = 256` for
//!    `Q > 4`, with parallel SIMD reverse prefix scan, early exit, and
//!    warp-aggregated emit). 12-round `mlx-performance-profiler` verdicts
//!    (`qwen4-kernel-verdicts`) proved `-81.5%` to `-84.6%` GPU span at `Q = 1`
//!    (`16K–115K`), `-84.5%` to `-87.2%` at `Q = 3`, and `-82.6%` to `-91.7%`
//!    at `Q = 512`.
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

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::integer as integer_template_argument;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_PREFILL,
    ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_PREFILL_NAX, ASTRO_FAMILY_QWEN35_TOPK_BLOCK_INDICES,
};

use super::sparse_attention_kernels::{
    CommonSdpaGeometry, SparseBlockSdpaInputs, launch_in_place_sdpa_kernel,
    validated_common_sdpa_geometry,
};

const SIMD_WIDTH: i32 = 32;
const TOPK_WIDE_Q_THREADS: i32 = 256;
const TOPK_SMALL_Q_THREADS: i32 = 1024;
/// Maximum query rows routed to the 1024-thread register-cached radix top-K
/// specialization (`Q = 1..=4` decode/verify windows).
const TOPK_SMALL_Q_MAX_ROWS: i32 = 4;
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

/// Declared Metal kernels for Qwen 4 / Flash-Next sparse prefill and top-K.
#[derive(Debug)]
pub struct SparseAttentionPrefillKernels {
    topk_block_indices: MlxMetalKernel,
    sparse_block_sdpa_prefill: MlxMetalKernel,
    sparse_block_sdpa_prefill_nax: MlxMetalKernel,
    nax_prefill_enabled: bool,
}

impl SparseAttentionPrefillKernels {
    /// Declares all prefill/top-K sparse-attention Metal kernels.
    /// The M5 NAX kernel starts disabled until `prove_prefill_sdpa_nax_kernel`
    /// proves it on the active GPU (non-M5 GPUs keep the scalar fallback).
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            topk_block_indices: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_TOPK_BLOCK_INDICES, &[])?,
            sparse_block_sdpa_prefill: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_PREFILL,
                &[],
            )?,
            sparse_block_sdpa_prefill_nax: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_PREFILL_NAX,
                &[],
            )?,
            nax_prefill_enabled: false,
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
                integer_template_argument("KEPT", kept_block_count),
                integer_template_argument("TG", threadgroup_size),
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
