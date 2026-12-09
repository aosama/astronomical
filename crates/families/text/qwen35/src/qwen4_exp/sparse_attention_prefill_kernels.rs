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

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::integer as integer_template_argument;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_PREFILL, ASTRO_FAMILY_QWEN35_TOPK_BLOCK_INDICES,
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

/// Declared Metal kernels for Qwen 4 / Flash-Next sparse prefill and top-K.
#[derive(Debug)]
pub struct SparseAttentionPrefillKernels {
    topk_block_indices: MlxMetalKernel,
    sparse_block_sdpa_prefill: MlxMetalKernel,
}

impl SparseAttentionPrefillKernels {
    /// Declares both prefill/top-K sparse-attention Metal kernels.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            topk_block_indices: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_TOPK_BLOCK_INDICES, &[])?,
            sparse_block_sdpa_prefill: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_SPARSE_BLOCK_SDPA_PREFILL,
                &[],
            )?,
        })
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
    /// prefill (`Q > 16`) using the profiler-tuned `HEADS_PER_SIMD`.
    pub fn sparse_block_sdpa_prefill(
        &self,
        runtime: &MlxRuntime,
        inputs: &SparseBlockSdpaInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        self.sparse_block_sdpa_prefill_with_heads_per_simd(
            runtime,
            inputs,
            DEFAULT_PREFILL_SDPA_HEADS_PER_SIMD,
        )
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
            inputs,
            &common,
            &[common.output_spec()],
            [
                SIMD_WIDTH,
                simdgroups_per_kv_head * common.kv_heads,
                common.query_count,
            ],
            [SIMD_WIDTH, simdgroups_per_kv_head, 1],
            ("HEADS_PER_SIMD", heads_per_simd),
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
