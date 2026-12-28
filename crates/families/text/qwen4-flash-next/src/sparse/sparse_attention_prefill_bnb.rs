//! Dual query-tile x key-superblock L2-ball convex branch-and-bound QSA prefill
//! Metal kernel launcher and startup parity proof (`Q > 8`, `Q_TILE = 16`,
//! `M = 32`, `H_IDX = 4`, `D = 128`, issue #3589).
//!
//! Exploits consecutive-token query and key clustering in Qwen 4's long-context
//! indexer (`partial_rotary_factor = 0.25`, `rope_theta = 10,000,000`):
//! 1. `qsa_prefill_query_balls`: computes `[1, 4, T_q, 128]` float32 query-tile
//!    centroids `nu_{h,t}`, centroid norms, and conservative radii `r_{h,t}`.
//! 2. `qsa_prefill_tile_bounds`: evaluates `[1, T_q, G]` centroid anchor scores
//!    and dual-L2-ball Cauchy-Schwarz upper bounds `U(t, g)` over `512` pairs.
//! 3. `qsa_prefill_tile_prune`: finds certified tile floor `tau_t = min_{q in t} tau_{K,seed}(q)`
//!    from up to 32 anchor super-blocks and compacts surviving super-blocks.
//! 4. `qsa_prefill_score_surviving_nax` (Metal 4 NAX `matmul2d(16, 32, 128)`) or
//!    `qsa_prefill_score_surviving` (Metal 3 `simdgroup_float8x8`) + `qsa_indirect_topk`:
//!    scores only surviving tiles in zero-copy offset batches (`<= 128 MiB`
//!    working scratch) and returns bit-exact `uint32` `kept_blocks`.

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_INDIRECT_TOPK,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_QUERY_BALLS,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_SCORE_SURVIVING,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_SCORE_SURVIVING_NAX,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_TILE_BOUNDS,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_TILE_PRUNE,
};
use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::qsa_branch_and_bound_telemetry::{QsaBranchAndBoundGate, impl_qsa_bnb_gate_deref};
use super::sparse_attention_branch_and_bound::{
    QsaBranchAndBoundInputs, SUPPORTED_HEAD_COUNT, SUPPORTED_HEAD_DIMENSION, declare_qsa_kernel,
    launch_compacted_surviving_superblocks, launch_qsa_indirect_topk,
    launch_single_candidate_score_output, launch_two_f32_bound_outputs,
    validate_common_bnb_geometry,
};
use super::sparse_attention_kernels::{INDEXER_DIRECT_MAX_QUERY_ROWS, SIMD_WIDTH};
use super::sparse_attention_superblocks::{
    QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS, QSA_SUPERBLOCK_BLOCKS,
};

/// Consecutive prefill query rows grouped into one query L2 ball (`Q_TILE = 16`).
pub const QSA_PREFILL_BNB_QUERY_TILE: i32 = 16;
/// Measured M5 NAX prefill branch-and-bound crossover (`49,152` blocks = `196,608` tokens):
/// 12-round `mlx-performance-profiler` races (`q512`, 4 layers) showed flat
/// `indexer_block_scores_prefill_nax` is faster at `128K` (`5.60` vs `5.99 ms`
/// GPU span) while dual-ball NAX crosses and wins at `256K` (`10.96` vs `11.18 ms`,
/// `11/12` rounds) and `512K`, whereas Metal 3 `simdgroup_matrix` wins from `64K`
/// (`-42.6%` at `128K`, `-60.1%` at `256K`, `12/12` rounds).
pub const QSA_PREFILL_BNB_NAX_MIN_COMPLETE_BLOCKS: i32 = 49_152;
/// Maximum `candidate_scores` elements per in-graph batch (`33,554,432` floats = `128 MiB`,
/// running `Q = 512` in 1 zero-copy pass up to `256K` tokens and sub-batching at `query_offset`
/// with zero `queries` slicing copies above `256K`).
const MAX_BATCH_CANDIDATE_SCORE_ELEMENTS: i32 = 33_554_432;
const MAX_BATCH_QUERIES: i32 = 512;
const TILE_BOUNDS_SUPERBLOCKS_PER_TG: i32 = 8;
const INDIRECT_TOPK_THREADS_PER_TG: i32 = 256;

struct PrefillBatchGeometry {
    total_query_stride: i32,
    query_offset: i32,
    batch_query_count: i32,
    tile_count: i32,
    avail_superblocks: i32,
    total_superblocks: i32,
}

/// Declared Metal kernels for dual-ball QSA prefill convex branch-and-bound pruning.
#[derive(Debug)]
pub struct QsaPrefillBranchAndBoundKernels {
    query_balls: MlxMetalKernel,
    tile_bounds: MlxMetalKernel,
    tile_prune: MlxMetalKernel,
    score_surviving_metal3: MlxMetalKernel,
    score_surviving_nax: MlxMetalKernel,
    indirect_topk: MlxMetalKernel,
    nax_scorer_enabled: bool,
    gate: QsaBranchAndBoundGate,
}

impl_qsa_bnb_gate_deref!(QsaPrefillBranchAndBoundKernels);

impl QsaPrefillBranchAndBoundKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        let query_balls =
            declare_qsa_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_QUERY_BALLS)?;
        let tile_bounds =
            declare_qsa_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_TILE_BOUNDS)?;
        let tile_prune = declare_qsa_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_TILE_PRUNE)?;
        let score_surviving_metal3 =
            declare_qsa_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_SCORE_SURVIVING)?;
        let score_surviving_nax =
            declare_qsa_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PREFILL_SCORE_SURVIVING_NAX)?;
        let indirect_topk = declare_qsa_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_INDIRECT_TOPK)?;
        Ok(Self {
            query_balls,
            tile_bounds,
            tile_prune,
            score_surviving_metal3,
            score_surviving_nax,
            indirect_topk,
            nax_scorer_enabled: false,
            gate: QsaBranchAndBoundGate::default(),
        })
    }

    pub fn set_nax_scorer_enabled(&mut self, enabled: bool) {
        self.nax_scorer_enabled = enabled;
    }

    #[must_use]
    pub const fn is_nax_scorer_enabled(&self) -> bool {
        self.nax_scorer_enabled
    }

    /// Minimum complete block count for served dual-ball prefill activation:
    /// `49,152` (`192K` tokens) when M5 NAX prefill scoring is active, or
    /// `16,384` (`64K` tokens) on Metal 3 `simdgroup_matrix` GPUs.
    #[must_use]
    pub const fn min_complete_blocks(&self) -> i32 {
        if self.nax_scorer_enabled {
            QSA_PREFILL_BNB_NAX_MIN_COMPLETE_BLOCKS
        } else {
            QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS
        }
    }

    /// Gates dual-ball prefill branch-and-bound on [`Self::min_complete_blocks`]
    /// while recording below-crossover skips in standing telemetry.
    pub fn select_topk_blocks_above_crossover(
        &self,
        prefill_runtime: &MlxRuntime,
        prefill_inputs: &QsaBranchAndBoundInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let crossover_blocks = self.min_complete_blocks();
        if !self
            .gate
            .check_above_crossover(prefill_inputs.block_count, crossover_blocks)
        {
            return Ok(None);
        }
        self.select_topk_blocks(prefill_runtime, prefill_inputs)
    }

    /// Selects exact `kept_block_count` ascending `UInt32` block indices per
    /// prefill query (`Q > 8`) via dual-ball convex branch-and-bound pruning.
    pub fn select_topk_blocks(
        &self,
        prefill_runtime: &MlxRuntime,
        prefill_inputs: &QsaBranchAndBoundInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let use_nax = self.nax_scorer_enabled;
        self.gate
            .run_enabled(prefill_inputs.block_count, QSA_SUPERBLOCK_BLOCKS, || {
                self.select_topk_blocks_with_tier_unchecked(
                    prefill_runtime,
                    prefill_inputs,
                    use_nax,
                )
            })
    }

    /// Executes dual-ball prefill branch-and-bound regardless of `enabled`,
    /// selecting either the Metal 4 NAX `matmul2d(32, 32, 128)` scorer or the
    /// Metal 3 4-FMA butterfly scorer (used by startup proofs and A/B benchmarks).
    pub fn select_topk_blocks_with_tier_unchecked(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        use_nax_scorer: bool,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some((query_count, avail_sbs, total_sbs)) =
            validate_common_bnb_geometry(inputs, |rows| rows > INDEXER_DIRECT_MAX_QUERY_ROWS)
        else {
            return Ok(None);
        };
        let batch_cap = max_batch_queries_for_superblocks(total_sbs);
        let scale_scalar = runtime.array_from_f32(&[inputs.inverse_sqrt_head_dimension], &[])?;
        if query_count <= batch_cap {
            return self
                .run_one_query_batch(
                    runtime,
                    inputs,
                    (query_count, 0, query_count, avail_sbs, total_sbs),
                    &scale_scalar,
                    use_nax_scorer,
                )
                .map(Some);
        }
        let mut batch_kept = Vec::new();
        let mut q_start = 0_i32;
        while q_start < query_count {
            let q_end = (q_start + batch_cap).min(query_count);
            batch_kept.push(self.run_one_query_batch(
                runtime,
                inputs,
                (query_count, q_start, q_end - q_start, avail_sbs, total_sbs),
                &scale_scalar,
                use_nax_scorer,
            )?);
            q_start = q_end;
        }
        let refs: Vec<&MlxArray> = batch_kept.iter().collect();
        Ok(Some(runtime.concatenate_axis(&refs, 1)?))
    }

    fn run_one_query_batch(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        (total_q, q_offset, batch_q, avail_sbs, total_sbs): (i32, i32, i32, i32, i32),
        scale_scalar: &MlxArray,
        use_nax_scorer: bool,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let tile_count = (batch_q + QSA_PREFILL_BNB_QUERY_TILE - 1) / QSA_PREFILL_BNB_QUERY_TILE;
        let geometry = PrefillBatchGeometry {
            total_query_stride: total_q,
            query_offset: q_offset,
            batch_query_count: batch_q,
            tile_count,
            avail_superblocks: avail_sbs,
            total_superblocks: total_sbs,
        };
        let [q_centroids, q_norms, q_radii] =
            self.launch_query_balls(runtime, inputs.queries, &geometry)?;
        let [center_scores, upper_bounds] = self.launch_tile_bounds(
            runtime,
            (&q_centroids, &q_norms, &q_radii),
            inputs,
            &geometry,
            scale_scalar,
        )?;
        let [surviving_sbs, surviving_counts] = self.launch_tile_prune(
            runtime,
            inputs,
            (&center_scores, &upper_bounds),
            &geometry,
            scale_scalar,
        )?;
        let candidate_scores = self.launch_score_surviving(
            runtime,
            inputs,
            (&surviving_sbs, &surviving_counts),
            &geometry,
            scale_scalar,
            use_nax_scorer,
        )?;
        let prefill_topk_args = (
            geometry.batch_query_count,
            geometry.total_superblocks,
            inputs.kept_block_count,
            QSA_PREFILL_BNB_QUERY_TILE,
            INDIRECT_TOPK_THREADS_PER_TG,
        );
        launch_qsa_indirect_topk(
            runtime,
            &self.indirect_topk,
            (&candidate_scores, &surviving_sbs, &surviving_counts),
            prefill_topk_args,
        )
    }

    fn launch_query_balls(
        &self,
        runtime: &MlxRuntime,
        queries: &MlxArray,
        geometry: &PrefillBatchGeometry,
    ) -> Result<[MlxArray; 3], MlxRuntimeError> {
        let dims = runtime.array_from_i32(
            &[
                geometry.total_query_stride,
                geometry.query_offset,
                geometry.batch_query_count,
                geometry.tile_count,
            ],
            &[4],
        )?;
        let scalar_shape = vec![1, SUPPORTED_HEAD_COUNT, geometry.tile_count];
        let outputs = runtime.apply_metal_kernel(
            &self.query_balls,
            &[queries, &dims],
            &[
                MlxMetalKernelOutput::new(
                    vec![
                        1,
                        SUPPORTED_HEAD_COUNT,
                        geometry.tile_count,
                        SUPPORTED_HEAD_DIMENSION,
                    ],
                    MlxDtype::Float32,
                ),
                MlxMetalKernelOutput::new(scalar_shape.clone(), MlxDtype::Float32),
                MlxMetalKernelOutput::new(scalar_shape, MlxDtype::Float32),
            ],
            [SIMD_WIDTH, geometry.tile_count, SUPPORTED_HEAD_COUNT],
            [SIMD_WIDTH, 1, 1],
            &[
                dtype_arg("T", MlxDtype::BFloat16),
                int_arg("Q_TILE", QSA_PREFILL_BNB_QUERY_TILE),
            ],
        )?;
        outputs
            .try_into()
            .map_err(|_| MlxRuntimeError::RuntimeOperation {
                operation: "launch qsa_prefill_query_balls",
                description: "expected 3 query ball outputs".to_owned(),
            })
    }

    fn launch_tile_bounds(
        &self,
        runtime: &MlxRuntime,
        (q_centroids, q_norms, q_radii): (&MlxArray, &MlxArray, &MlxArray),
        inputs: &QsaBranchAndBoundInputs<'_>,
        geometry: &PrefillBatchGeometry,
        scale_scalar: &MlxArray,
    ) -> Result<[MlxArray; 2], MlxRuntimeError> {
        let dims = runtime.array_from_i32(
            &[
                geometry.query_offset,
                geometry.batch_query_count,
                geometry.tile_count,
                geometry.avail_superblocks,
                geometry.total_superblocks,
            ],
            &[5],
        )?;
        launch_two_f32_bound_outputs(
            runtime,
            &self.tile_bounds,
            &[q_centroids, q_norms, q_radii],
            inputs,
            (&dims, scale_scalar),
            (
                geometry.tile_count,
                geometry.total_superblocks,
                (geometry.tile_count + 1) / 2,
                TILE_BOUNDS_SUPERBLOCKS_PER_TG,
            ),
            &[int_arg("Q_TILE", QSA_PREFILL_BNB_QUERY_TILE)],
        )
    }

    fn launch_tile_prune(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        (center_scores, upper_bounds): (&MlxArray, &MlxArray),
        geometry: &PrefillBatchGeometry,
        scale_scalar: &MlxArray,
    ) -> Result<[MlxArray; 2], MlxRuntimeError> {
        let dims = runtime.array_from_i32(
            &[
                geometry.total_query_stride,
                geometry.query_offset,
                geometry.batch_query_count,
                geometry.tile_count,
                inputs.block_count,
                geometry.total_superblocks,
                geometry.avail_superblocks,
            ],
            &[7],
        )?;
        launch_compacted_surviving_superblocks(
            runtime,
            &self.tile_prune,
            &inputs.kernel_inputs_with_pair(center_scores, upper_bounds, &dims, scale_scalar),
            (geometry.tile_count, geometry.total_superblocks),
            &[
                dtype_arg("T", MlxDtype::BFloat16),
                int_arg("KEPT", inputs.kept_block_count),
                int_arg("Q_TILE", QSA_PREFILL_BNB_QUERY_TILE),
            ],
        )
    }

    fn launch_score_surviving(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        (surviving_sbs, surviving_counts): (&MlxArray, &MlxArray),
        geometry: &PrefillBatchGeometry,
        scale_scalar: &MlxArray,
        use_nax_scorer: bool,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let dims = runtime.array_from_i32(
            &[
                geometry.total_query_stride,
                geometry.query_offset,
                geometry.batch_query_count,
                inputs.block_count,
                geometry.total_superblocks,
            ],
            &[5],
        )?;
        let kernel_inputs =
            inputs.kernel_inputs_with_pair(surviving_sbs, surviving_counts, &dims, scale_scalar);
        let shape_grid = (
            geometry.batch_query_count,
            geometry.tile_count,
            geometry.total_superblocks,
        );
        if use_nax_scorer {
            launch_single_candidate_score_output(
                runtime,
                &self.score_surviving_nax,
                &kernel_inputs,
                shape_grid,
                &[
                    dtype_arg("T", MlxDtype::BFloat16),
                    int_arg("H_IDX", SUPPORTED_HEAD_COUNT),
                    int_arg("D", SUPPORTED_HEAD_DIMENSION),
                    int_arg("Q_TILE", QSA_PREFILL_BNB_QUERY_TILE),
                ],
            )
        } else {
            launch_single_candidate_score_output(
                runtime,
                &self.score_surviving_metal3,
                &kernel_inputs,
                shape_grid,
                &[
                    dtype_arg("T", MlxDtype::BFloat16),
                    int_arg("Q_TILE", QSA_PREFILL_BNB_QUERY_TILE),
                ],
            )
        }
    }
}

fn max_batch_queries_for_superblocks(total_superblocks: i32) -> i32 {
    let cols = (total_superblocks * QSA_SUPERBLOCK_BLOCKS).max(1);
    let raw_rows = MAX_BATCH_CANDIDATE_SCORE_ELEMENTS / cols;
    let tile_aligned = (raw_rows / QSA_PREFILL_BNB_QUERY_TILE) * QSA_PREFILL_BNB_QUERY_TILE;
    tile_aligned.clamp(QSA_PREFILL_BNB_QUERY_TILE, MAX_BATCH_QUERIES)
}

#[path = "sparse_attention_prefill_bnb_proof.rs"]
mod sparse_attention_prefill_bnb_proof;
pub(super) use sparse_attention_prefill_bnb_proof::{
    prove_qsa_branch_and_bound_kernels, prove_qsa_prefill_branch_and_bound_kernels,
};

#[cfg(test)]
#[path = "sparse_attention_prefill_bnb_tests.rs"]
mod sparse_attention_prefill_bnb_tests;
