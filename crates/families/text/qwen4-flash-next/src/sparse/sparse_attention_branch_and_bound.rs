//! Exact convex branch-and-bound QSA super-block pyramid Metal kernel launcher
//! and startup parity proof (`Q = 1..=8`, `H_IDX = 4`, `D = 128`, issue #3575).
//!
//! Replaces the `O(B)` full `block_keys` scan and multi-pass `[1, Q, B]` DRAM
//! re-reads above `16,384` blocks (`64K` tokens) with a 4-stage GPU graph:
//! 1. `qsa_ball_bounds`: `[1, Q, G]` Jensen lower + Cauchy-Schwarz upper bounds.
//! 2. `qsa_prune_superblocks`: seed floor `tau_K` + ascending super-block compaction.
//! 3. `qsa_score_surviving`: scores only surviving super-blocks (~6.6%–12%).
//! 4. `qsa_indirect_topk`: exact ascending `uint32` top-K with lower-index ties.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template::{
    dtype as dtype_template_argument, integer as integer_template_argument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_BALL_BOUNDS, ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_INDIRECT_TOPK,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PRUNE_SUPERBLOCKS,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_SCORE_SURVIVING,
};

use super::qsa_branch_and_bound_telemetry::{QsaBranchAndBoundGate, impl_qsa_bnb_gate_deref};
use super::sparse_attention_kernels::{
    INDEXER_DIRECT_MAX_QUERY_ROWS, SIMD_WIDTH, validated_indexer_bf16_shapes,
};
use super::sparse_attention_superblocks::{
    QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS, QSA_SUPERBLOCK_BLOCKS,
    compute_superblock_centroids_and_radii,
};

pub(super) const SUPPORTED_HEAD_COUNT: i32 = 4;
pub(super) const SUPPORTED_HEAD_DIMENSION: i32 = 128;
pub(super) const PRUNE_THREADS_PER_TG: i32 = 256;
const BALL_BOUNDS_SUPERBLOCKS_PER_TG: i32 = 8;
const DEFAULT_INDIRECT_TOPK_THREADS_PER_TG: i32 = 1024;
/// Candidate threadgroup widths for `qsa_indirect_topk`, probed largest-first
/// at startup so M5 keeps 1024-thread register residency while M1–M4 adapt to
/// their per-pipeline `maxTotalThreadsPerThreadgroup` limit.
pub(super) const INDIRECT_TOPK_THREADGROUP_CANDIDATES: [i32; 3] = [1024, 512, 256];

/// Validated inputs for one convex branch-and-bound QSA block-selection pass.
pub struct QsaBranchAndBoundInputs<'a> {
    pub queries: &'a MlxArray,
    pub block_keys: &'a MlxArray,
    pub superblock_centroids: &'a MlxArray,
    pub superblock_radii: &'a MlxArray,
    pub complete_counts: &'a MlxArray,
    pub block_count: i32,
    pub kept_block_count: i32,
    pub inverse_sqrt_head_dimension: f32,
}

impl<'a> QsaBranchAndBoundInputs<'a> {
    pub(super) const fn from_pyramid(
        (queries, block_keys, complete_counts): (&'a MlxArray, &'a MlxArray, &'a MlxArray),
        (superblock_centroids, superblock_radii): (&'a MlxArray, &'a MlxArray),
        (block_count, kept_block_count, inverse_sqrt_head_dimension): (i32, i32, f32),
    ) -> Self {
        Self {
            queries,
            block_keys,
            superblock_centroids,
            superblock_radii,
            complete_counts,
            block_count,
            kept_block_count,
            inverse_sqrt_head_dimension,
        }
    }

    pub(super) const fn as_prefill_score_inputs(
        &self,
    ) -> super::sparse_attention_prefill_kernels::PrefillIndexerBlockScoreInputs<'a> {
        super::sparse_attention_prefill_kernels::PrefillIndexerBlockScoreInputs {
            queries: self.queries,
            block_keys: self.block_keys,
            complete_counts: self.complete_counts,
            block_count: self.block_count,
            inverse_sqrt_head_dimension: self.inverse_sqrt_head_dimension,
        }
    }

    pub(super) fn kernel_inputs_with_pair(
        &self,
        first_aux: &'a MlxArray,
        second_aux: &'a MlxArray,
        dims: &'a MlxArray,
        scale_scalar: &'a MlxArray,
    ) -> [&'a MlxArray; 7] {
        [
            self.queries,
            self.block_keys,
            first_aux,
            second_aux,
            self.complete_counts,
            dims,
            scale_scalar,
        ]
    }
}

/// Declared Metal kernels for QSA convex branch-and-bound super-block pruning.
#[derive(Debug)]
pub struct QsaBranchAndBoundKernels {
    qsa_ball_bounds: MlxMetalKernel,
    qsa_prune_superblocks: MlxMetalKernel,
    qsa_score_surviving: MlxMetalKernel,
    qsa_indirect_topk: MlxMetalKernel,
    indirect_topk_threads: i32,
    gate: QsaBranchAndBoundGate,
}

impl_qsa_bnb_gate_deref!(QsaBranchAndBoundKernels);

struct ValidatedBranchAndBoundGeometry {
    query_count: i32,
    avail_superblocks: i32,
    total_superblocks: i32,
}

impl QsaBranchAndBoundKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            qsa_ball_bounds: declare_qsa_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_BALL_BOUNDS)?,
            qsa_prune_superblocks: declare_qsa_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PRUNE_SUPERBLOCKS,
            )?,
            qsa_score_surviving: declare_qsa_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_SCORE_SURVIVING,
            )?,
            qsa_indirect_topk: declare_qsa_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_INDIRECT_TOPK,
            )?,
            indirect_topk_threads: DEFAULT_INDIRECT_TOPK_THREADS_PER_TG,
            gate: QsaBranchAndBoundGate::default(),
        })
    }

    pub(crate) fn set_indirect_topk_threads(&mut self, threads_per_tg: i32) {
        if matches!(threads_per_tg, 256 | 512 | 1024) {
            self.indirect_topk_threads = threads_per_tg;
        }
    }

    #[must_use]
    pub const fn indirect_topk_threads(&self) -> i32 {
        self.indirect_topk_threads
    }

    /// Gates `select_topk_blocks` on `inputs.block_count > QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS`
    /// while recording standing telemetry for below-crossover skips (#3592).
    pub fn select_topk_blocks_above_crossover(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !self
            .gate
            .check_above_crossover(inputs.block_count, QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS)
        {
            return Ok(None);
        }
        self.select_topk_blocks(runtime, inputs)
    }

    /// Selects the exact `kept_block_count` highest-scoring block indices per
    /// query (`[1, Q, kept_block_count]` `UInt32` in ascending order) via
    /// convex branch-and-bound super-block pruning, or returns `Ok(None)` when
    /// disabled or outside the proven `H_IDX = 4, D = 128, Q <= 8` contract.
    pub fn select_topk_blocks(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        self.gate
            .run_enabled(inputs.block_count, QSA_SUPERBLOCK_BLOCKS, || {
                self.select_topk_blocks_unchecked_enable(runtime, inputs)
            })
    }

    /// Runs the 4-kernel branch-and-bound selection pipeline regardless of the
    /// startup `enabled` flag (used by load-time capability proofs and A/B benchmarks).
    pub fn select_topk_blocks_unchecked_enable(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        self.select_topk_blocks_with_threads(runtime, inputs, self.indirect_topk_threads)
    }

    pub(crate) fn select_topk_blocks_with_threads(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        indirect_topk_threads: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if !matches!(indirect_topk_threads, 256 | 512 | 1024) {
            return Ok(None);
        }
        let Some(geometry) = validate_branch_and_bound_inputs(inputs) else {
            return Ok(None);
        };
        let scale_scalar = runtime.array_from_f32(&[inputs.inverse_sqrt_head_dimension], &[])?;
        let [lower_bounds, upper_bounds] =
            self.launch_ball_bounds(runtime, inputs, &geometry, &scale_scalar)?;
        let [surviving_sbs, surviving_counts] = self.launch_prune_superblocks(
            runtime,
            inputs,
            &lower_bounds,
            &upper_bounds,
            &geometry,
            &scale_scalar,
        )?;
        let candidate_scores = self.launch_score_surviving(
            runtime,
            inputs,
            &surviving_sbs,
            &surviving_counts,
            &geometry,
            &scale_scalar,
        )?;
        let topk_grid = (
            geometry.query_count,
            geometry.total_superblocks,
            inputs.kept_block_count,
            1,
            indirect_topk_threads,
        );
        launch_qsa_indirect_topk(
            runtime,
            &self.qsa_indirect_topk,
            (&candidate_scores, &surviving_sbs, &surviving_counts),
            topk_grid,
        )
        .map(Some)
    }

    fn launch_ball_bounds(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        geometry: &ValidatedBranchAndBoundGeometry,
        scale_scalar: &MlxArray,
    ) -> Result<[MlxArray; 2], MlxRuntimeError> {
        let dims = runtime.array_from_i32(
            &[
                geometry.query_count,
                geometry.avail_superblocks,
                geometry.total_superblocks,
            ],
            &[3],
        )?;
        launch_two_f32_bound_outputs(
            runtime,
            &self.qsa_ball_bounds,
            &[inputs.queries],
            inputs,
            (&dims, scale_scalar),
            (
                geometry.query_count,
                geometry.total_superblocks,
                (geometry.query_count + 1) / 2,
                BALL_BOUNDS_SUPERBLOCKS_PER_TG,
            ),
            &[dtype_template_argument("T", MlxDtype::BFloat16)],
        )
    }

    fn launch_prune_superblocks(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        lower_bounds: &MlxArray,
        upper_bounds: &MlxArray,
        geometry: &ValidatedBranchAndBoundGeometry,
        scale_scalar: &MlxArray,
    ) -> Result<[MlxArray; 2], MlxRuntimeError> {
        let dims = runtime.array_from_i32(
            &[
                geometry.query_count,
                inputs.block_count,
                geometry.total_superblocks,
                geometry.avail_superblocks,
            ],
            &[4],
        )?;
        launch_compacted_surviving_superblocks(
            runtime,
            &self.qsa_prune_superblocks,
            &inputs.kernel_inputs_with_pair(lower_bounds, upper_bounds, &dims, scale_scalar),
            (geometry.query_count, geometry.total_superblocks),
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("KEPT", inputs.kept_block_count),
            ],
        )
    }

    fn launch_score_surviving(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
        surviving_sbs: &MlxArray,
        surviving_counts: &MlxArray,
        geometry: &ValidatedBranchAndBoundGeometry,
        scale_scalar: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let dims = runtime.array_from_i32(
            &[
                geometry.query_count,
                inputs.block_count,
                geometry.total_superblocks,
            ],
            &[3],
        )?;
        launch_single_candidate_score_output(
            runtime,
            &self.qsa_score_surviving,
            &inputs.kernel_inputs_with_pair(surviving_sbs, surviving_counts, &dims, scale_scalar),
            (
                geometry.query_count,
                geometry.query_count,
                geometry.total_superblocks,
            ),
            &[dtype_template_argument("T", MlxDtype::BFloat16)],
        )
    }
}

pub(super) fn declare_qsa_kernel(
    spec: &metal_kernel_declarations::MetalKernelSource,
) -> Result<MlxMetalKernel, MlxRuntimeError> {
    declare_metal_kernel(spec, &[])
}

pub(super) fn launch_two_f32_bound_outputs(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    query_prefix_inputs: &[&MlxArray],
    bnb_inputs: &QsaBranchAndBoundInputs<'_>,
    (dims, scale_scalar): (&MlxArray, &MlxArray),
    (row_groups, total_superblocks, grid_y, sbs_per_tg): (i32, i32, i32, i32),
    template_args: &[mlx_bridge::MlxMetalKernelTemplateArgument],
) -> Result<[MlxArray; 2], MlxRuntimeError> {
    let mut kernel_inputs = Vec::with_capacity(query_prefix_inputs.len() + 5);
    kernel_inputs.extend_from_slice(query_prefix_inputs);
    kernel_inputs.extend_from_slice(&[
        bnb_inputs.superblock_centroids,
        bnb_inputs.superblock_radii,
        bnb_inputs.complete_counts,
        dims,
        scale_scalar,
    ]);
    let sb_groups = (total_superblocks + sbs_per_tg - 1) / sbs_per_tg;
    let bound_shape = vec![1, row_groups, total_superblocks];
    let outputs = runtime.apply_metal_kernel(
        kernel,
        &kernel_inputs,
        &[
            MlxMetalKernelOutput::new(bound_shape.clone(), MlxDtype::Float32),
            MlxMetalKernelOutput::new(bound_shape, MlxDtype::Float32),
        ],
        [sb_groups * SIMD_WIDTH, grid_y, 1],
        [SIMD_WIDTH, 1, 1],
        template_args,
    )?;
    outputs
        .try_into()
        .map_err(|_| MlxRuntimeError::RuntimeOperation {
            operation: "launch qsa bound kernel",
            description: "expected 2 float32 bound outputs".to_owned(),
        })
}

pub(super) fn launch_compacted_surviving_superblocks(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    kernel_inputs: &[&MlxArray],
    (row_groups, total_superblocks): (i32, i32),
    template_args: &[mlx_bridge::MlxMetalKernelTemplateArgument],
) -> Result<[MlxArray; 2], MlxRuntimeError> {
    let outputs = runtime.apply_metal_kernel(
        kernel,
        kernel_inputs,
        &[
            MlxMetalKernelOutput::new(vec![1, row_groups, total_superblocks], MlxDtype::Int32),
            MlxMetalKernelOutput::new(vec![row_groups], MlxDtype::Int32),
        ],
        [PRUNE_THREADS_PER_TG, row_groups, 1],
        [PRUNE_THREADS_PER_TG, 1, 1],
        template_args,
    )?;
    outputs
        .try_into()
        .map_err(|_| MlxRuntimeError::RuntimeOperation {
            operation: "launch qsa prune superblocks",
            description: "expected surviving_sbs and surviving_counts".to_owned(),
        })
}

pub(super) fn launch_single_candidate_score_output(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    kernel_inputs: &[&MlxArray],
    (query_rows, grid_y, total_superblocks): (i32, i32, i32),
    template_args: &[mlx_bridge::MlxMetalKernelTemplateArgument],
) -> Result<MlxArray, MlxRuntimeError> {
    let max_candidates = total_superblocks * QSA_SUPERBLOCK_BLOCKS;
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        kernel_inputs,
        &[MlxMetalKernelOutput::new(
            vec![1, query_rows, max_candidates],
            MlxDtype::Float32,
        )],
        [total_superblocks * SIMD_WIDTH, grid_y, 1],
        [SIMD_WIDTH, 1, 1],
        template_args,
    )?;
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "launch qsa score surviving",
            description: "score_surviving returned no output".to_owned(),
        })
}

pub(super) fn launch_qsa_indirect_topk(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    (candidate_scores, surviving_sbs, surviving_counts): (&MlxArray, &MlxArray, &MlxArray),
    (query_count, total_superblocks, kept_block_count, q_tile, threads_per_tg): (
        i32,
        i32,
        i32,
        i32,
        i32,
    ),
) -> Result<MlxArray, MlxRuntimeError> {
    let total_sbs_array = runtime.array_from_i32(&[total_superblocks], &[1])?;
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        &[
            candidate_scores,
            surviving_sbs,
            surviving_counts,
            &total_sbs_array,
        ],
        &[MlxMetalKernelOutput::new(
            vec![1, query_count, kept_block_count],
            MlxDtype::UInt32,
        )],
        [threads_per_tg, query_count, 1],
        [threads_per_tg, 1, 1],
        &[
            integer_template_argument("KEPT", kept_block_count),
            integer_template_argument("Q_TILE", q_tile),
            integer_template_argument("TG", threads_per_tg),
        ],
    )?;
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "launch qsa_indirect_topk",
            description: "qsa_indirect_topk returned no output".to_owned(),
        })
}

fn validate_branch_and_bound_inputs(
    inputs: &QsaBranchAndBoundInputs<'_>,
) -> Option<ValidatedBranchAndBoundGeometry> {
    let (query_count, avail_superblocks, total_superblocks) =
        validate_common_bnb_geometry(inputs, |rows| {
            (1..=INDEXER_DIRECT_MAX_QUERY_ROWS).contains(&rows)
        })?;
    Some(ValidatedBranchAndBoundGeometry {
        query_count,
        avail_superblocks,
        total_superblocks,
    })
}

pub(super) fn validate_common_bnb_geometry(
    inputs: &QsaBranchAndBoundInputs<'_>,
    valid_query_count: impl FnOnce(i32) -> bool,
) -> Option<(i32, i32, i32)> {
    let (head_count, query_count, head_dimension) =
        validated_indexer_bf16_shapes(inputs.queries, inputs.block_keys)?;
    let query_and_head_ok = head_count == SUPPORTED_HEAD_COUNT
        && head_dimension == SUPPORTED_HEAD_DIMENSION
        && valid_query_count(query_count);
    if !query_and_head_ok || !branch_and_bound_counts_valid(inputs, query_count) {
        return None;
    }
    let avail_superblocks = validated_superblock_metadata_rows(inputs)?;
    let total_superblocks =
        (inputs.block_count + QSA_SUPERBLOCK_BLOCKS - 1) / QSA_SUPERBLOCK_BLOCKS;
    Some((
        query_count,
        avail_superblocks.min(inputs.block_count / QSA_SUPERBLOCK_BLOCKS),
        total_superblocks,
    ))
}

fn branch_and_bound_counts_valid(inputs: &QsaBranchAndBoundInputs<'_>, query_count: i32) -> bool {
    let supported_kept = matches!(inputs.kept_block_count, 4 | 16 | 512);
    supported_kept
        && inputs.block_count > inputs.kept_block_count
        && inputs.block_keys.shape()[2] >= inputs.block_count
        && inputs.complete_counts.dtype() == MlxDtype::Int32
        && inputs.complete_counts.shape() == [query_count]
}

pub(super) fn validated_superblock_metadata_rows(
    inputs: &QsaBranchAndBoundInputs<'_>,
) -> Option<i32> {
    if inputs.superblock_centroids.dtype() != MlxDtype::Float32
        || inputs.superblock_radii.dtype() != MlxDtype::Float32
    {
        return None;
    }
    let centroid_shape = inputs.superblock_centroids.shape();
    let radii_shape = inputs.superblock_radii.shape();
    let shapes_ok = centroid_shape.len() == 4
        && radii_shape.len() == 4
        && [centroid_shape[0], centroid_shape[1], centroid_shape[3]]
            == [1, 1, SUPPORTED_HEAD_DIMENSION]
        && [radii_shape[0], radii_shape[1], radii_shape[3]] == [1, 1, 1]
        && centroid_shape[2] > 0
        && radii_shape[2] >= centroid_shape[2];
    shapes_ok.then_some(centroid_shape[2])
}

pub(super) fn build_superblock_pyramid_for_prefix(
    runtime: &MlxRuntime,
    block_keys: &MlxArray,
    block_count: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let full_superblocks = block_count / QSA_SUPERBLOCK_BLOCKS;
    let complete_prefix = runtime.slice(
        block_keys,
        &[0, 0, 0, 0],
        &[
            1,
            1,
            full_superblocks * QSA_SUPERBLOCK_BLOCKS,
            SUPPORTED_HEAD_DIMENSION,
        ],
        &[1, 1, 1, 1],
    )?;
    compute_superblock_centroids_and_radii(
        runtime,
        &complete_prefix,
        full_superblocks,
        SUPPORTED_HEAD_DIMENSION,
    )
}

pub(super) fn u32_index_arrays_equal(
    runtime: &MlxRuntime,
    left: &MlxArray,
    right: &MlxArray,
) -> Result<bool, MlxRuntimeError> {
    let left_i32 = runtime.astype(left, MlxDtype::Int32)?;
    let right_i32 = runtime.astype(right, MlxDtype::Int32)?;
    runtime.evaluate_arrays(&[&left_i32, &right_i32])?;
    Ok(left_i32.to_vec_i32()? == right_i32.to_vec_i32()?)
}

#[cfg(test)]
#[path = "sparse_attention_bnb_test_support.rs"]
pub(super) mod bnb_test_support;

pub(super) use super::sparse_attention_prefill_bnb::prove_qsa_branch_and_bound_kernels;

#[cfg(test)]
#[path = "sparse_attention_branch_and_bound_tests.rs"]
mod sparse_attention_branch_and_bound_tests;
