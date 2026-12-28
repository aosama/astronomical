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

use super::qsa_branch_and_bound_telemetry::{
    QsaBranchAndBoundTelemetry, QsaBranchAndBoundTelemetrySnapshot,
};
use super::sparse_attention_kernels::{
    INDEXER_DIRECT_MAX_QUERY_ROWS, SIMD_WIDTH, SparseAttentionKernels,
    validated_indexer_bf16_shapes,
};
use super::sparse_attention_superblocks::{
    QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS, QSA_SUPERBLOCK_BLOCKS,
    compute_superblock_centroids_and_radii,
};

const SUPPORTED_HEAD_COUNT: i32 = 4;
const SUPPORTED_HEAD_DIMENSION: i32 = 128;
const BALL_BOUNDS_SUPERBLOCKS_PER_TG: i32 = 8;
const PRUNE_THREADS_PER_TG: i32 = 256;
const DEFAULT_INDIRECT_TOPK_THREADS_PER_TG: i32 = 1024;
/// Candidate threadgroup widths for `qsa_indirect_topk`, probed largest-first
/// at startup so M5 keeps 1024-thread register residency while M1–M4 adapt to
/// their per-pipeline `maxTotalThreadsPerThreadgroup` limit.
const INDIRECT_TOPK_THREADGROUP_CANDIDATES: [i32; 3] = [1024, 512, 256];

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

/// Declared Metal kernels for QSA convex branch-and-bound super-block pruning.
#[derive(Debug)]
pub struct QsaBranchAndBoundKernels {
    qsa_ball_bounds: MlxMetalKernel,
    qsa_prune_superblocks: MlxMetalKernel,
    qsa_score_surviving: MlxMetalKernel,
    qsa_indirect_topk: MlxMetalKernel,
    indirect_topk_threads: i32,
    enabled: bool,
    telemetry: QsaBranchAndBoundTelemetry,
}

struct ValidatedBranchAndBoundGeometry {
    query_count: i32,
    avail_superblocks: i32,
    total_superblocks: i32,
}

impl QsaBranchAndBoundKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            qsa_ball_bounds: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_BALL_BOUNDS,
                &[],
            )?,
            qsa_prune_superblocks: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_PRUNE_SUPERBLOCKS,
                &[],
            )?,
            qsa_score_surviving: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_SCORE_SURVIVING,
                &[],
            )?,
            qsa_indirect_topk: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_QSA_INDIRECT_TOPK,
                &[],
            )?,
            indirect_topk_threads: DEFAULT_INDIRECT_TOPK_THREADS_PER_TG,
            enabled: false,
            telemetry: QsaBranchAndBoundTelemetry::default(),
        })
    }

    #[must_use]
    pub fn telemetry_snapshot(&self) -> QsaBranchAndBoundTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub fn reset_telemetry(&self) {
        self.telemetry.reset();
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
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

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Gates `select_topk_blocks` on `inputs.block_count > QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS`
    /// while recording standing telemetry for below-crossover skips (#3592).
    pub fn select_topk_blocks_above_crossover(
        &self,
        runtime: &MlxRuntime,
        inputs: &QsaBranchAndBoundInputs<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if inputs.block_count <= QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS {
            self.telemetry.record_attempt();
            self.telemetry.record_below_crossover_skip();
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
        self.telemetry.record_attempt();
        if !self.enabled {
            self.telemetry.record_disabled_skip();
            return Ok(None);
        }
        let outcome = self.select_topk_blocks_unchecked_enable(runtime, inputs)?;
        match outcome {
            Some(selected) => {
                let total_sbs =
                    (inputs.block_count + QSA_SUPERBLOCK_BLOCKS - 1) / QSA_SUPERBLOCK_BLOCKS;
                self.telemetry.record_served(total_sbs.max(0) as u64);
                Ok(Some(selected))
            }
            None => {
                self.telemetry.record_unsupported_shape_fallback();
                Ok(None)
            }
        }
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
        self.launch_indirect_topk(
            runtime,
            &candidate_scores,
            &surviving_sbs,
            &surviving_counts,
            &geometry,
            inputs.kept_block_count,
            indirect_topk_threads,
        )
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
        let sb_groups = (geometry.total_superblocks + BALL_BOUNDS_SUPERBLOCKS_PER_TG - 1)
            / BALL_BOUNDS_SUPERBLOCKS_PER_TG;
        let query_pairs = (geometry.query_count + 1) / 2;
        let bound_shape = vec![1, geometry.query_count, geometry.total_superblocks];
        let outputs = runtime.apply_metal_kernel(
            &self.qsa_ball_bounds,
            &[
                inputs.queries,
                inputs.superblock_centroids,
                inputs.superblock_radii,
                inputs.complete_counts,
                &dims,
                scale_scalar,
            ],
            &[
                MlxMetalKernelOutput::new(bound_shape.clone(), MlxDtype::Float32),
                MlxMetalKernelOutput::new(bound_shape, MlxDtype::Float32),
            ],
            [sb_groups * SIMD_WIDTH, query_pairs, 1],
            [SIMD_WIDTH, 1, 1],
            &[dtype_template_argument("T", MlxDtype::BFloat16)],
        )?;
        outputs
            .try_into()
            .map_err(|_| MlxRuntimeError::RuntimeOperation {
                operation: "launch qsa_ball_bounds",
                description: "expected 2 bound outputs".to_owned(),
            })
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
        let outputs = runtime.apply_metal_kernel(
            &self.qsa_prune_superblocks,
            &[
                inputs.queries,
                inputs.block_keys,
                lower_bounds,
                upper_bounds,
                inputs.complete_counts,
                &dims,
                scale_scalar,
            ],
            &[
                MlxMetalKernelOutput::new(
                    vec![1, geometry.query_count, geometry.total_superblocks],
                    MlxDtype::Int32,
                ),
                MlxMetalKernelOutput::new(vec![geometry.query_count], MlxDtype::Int32),
            ],
            [PRUNE_THREADS_PER_TG, geometry.query_count, 1],
            [PRUNE_THREADS_PER_TG, 1, 1],
            &[
                dtype_template_argument("T", MlxDtype::BFloat16),
                integer_template_argument("KEPT", inputs.kept_block_count),
            ],
        )?;
        outputs
            .try_into()
            .map_err(|_| MlxRuntimeError::RuntimeOperation {
                operation: "launch qsa_prune_superblocks",
                description: "expected surviving_sbs and surviving_counts".to_owned(),
            })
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
        let max_candidates = geometry.total_superblocks * QSA_SUPERBLOCK_BLOCKS;
        let mut outputs = runtime.apply_metal_kernel(
            &self.qsa_score_surviving,
            &[
                inputs.queries,
                inputs.block_keys,
                surviving_sbs,
                surviving_counts,
                inputs.complete_counts,
                &dims,
                scale_scalar,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, geometry.query_count, max_candidates],
                MlxDtype::Float32,
            )],
            [
                geometry.total_superblocks * SIMD_WIDTH,
                geometry.query_count,
                1,
            ],
            [SIMD_WIDTH, 1, 1],
            &[dtype_template_argument("T", MlxDtype::BFloat16)],
        )?;
        outputs
            .pop()
            .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
                operation: "launch qsa_score_surviving",
                description: "qsa_score_surviving returned no output".to_owned(),
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_indirect_topk(
        &self,
        runtime: &MlxRuntime,
        candidate_scores: &MlxArray,
        surviving_sbs: &MlxArray,
        surviving_counts: &MlxArray,
        geometry: &ValidatedBranchAndBoundGeometry,
        kept_block_count: i32,
        indirect_topk_threads: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let total_sbs_array = runtime.array_from_i32(&[geometry.total_superblocks], &[1])?;
        let outputs = runtime.apply_metal_kernel(
            &self.qsa_indirect_topk,
            &[
                candidate_scores,
                surviving_sbs,
                surviving_counts,
                &total_sbs_array,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, geometry.query_count, kept_block_count],
                MlxDtype::UInt32,
            )],
            [indirect_topk_threads, geometry.query_count, 1],
            [indirect_topk_threads, 1, 1],
            &[
                integer_template_argument("KEPT", kept_block_count),
                integer_template_argument("TG", indirect_topk_threads),
            ],
        )?;
        Ok(outputs.into_iter().next())
    }
}

fn validate_branch_and_bound_inputs(
    inputs: &QsaBranchAndBoundInputs<'_>,
) -> Option<ValidatedBranchAndBoundGeometry> {
    let (head_count, query_count, head_dimension) =
        validated_indexer_bf16_shapes(inputs.queries, inputs.block_keys)?;
    let query_and_head_ok = head_count == SUPPORTED_HEAD_COUNT
        && head_dimension == SUPPORTED_HEAD_DIMENSION
        && (1..=INDEXER_DIRECT_MAX_QUERY_ROWS).contains(&query_count);
    if !query_and_head_ok || !branch_and_bound_counts_valid(inputs, query_count) {
        return None;
    }
    let avail_superblocks = validated_superblock_metadata_rows(inputs)?;
    let total_superblocks =
        (inputs.block_count + QSA_SUPERBLOCK_BLOCKS - 1) / QSA_SUPERBLOCK_BLOCKS;
    Some(ValidatedBranchAndBoundGeometry {
        query_count,
        avail_superblocks: avail_superblocks.min(inputs.block_count / QSA_SUPERBLOCK_BLOCKS),
        total_superblocks,
    })
}

fn branch_and_bound_counts_valid(inputs: &QsaBranchAndBoundInputs<'_>, query_count: i32) -> bool {
    let supported_kept = matches!(inputs.kept_block_count, 4 | 16 | 512);
    supported_kept
        && inputs.block_count > inputs.kept_block_count
        && inputs.block_keys.shape()[2] >= inputs.block_count
        && inputs.complete_counts.dtype() == MlxDtype::Int32
        && inputs.complete_counts.shape() == [query_count]
}

fn validated_superblock_metadata_rows(inputs: &QsaBranchAndBoundInputs<'_>) -> Option<i32> {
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

struct BranchAndBoundProofFixture {
    queries: MlxArray,
    block_keys: MlxArray,
    centroids: MlxArray,
    radii: MlxArray,
    complete_counts: MlxArray,
    block_count: i32,
    kept_count: i32,
    inv_sqrt_d: f32,
}

fn build_branch_and_bound_proof_fixture(
    runtime: &MlxRuntime,
) -> Result<BranchAndBoundProofFixture, MlxRuntimeError> {
    let (query_count, block_count, kept_count) = (3_i32, 135_i32, 16_i32);
    let full_superblocks = block_count / QSA_SUPERBLOCK_BLOCKS;
    let queries = super::sparse_attention_proof::deterministic_proof_bf16(
        runtime,
        &[1, 4, query_count, 128],
        0.6,
    )?;
    let block_keys = super::sparse_attention_proof::deterministic_proof_bf16(
        runtime,
        &[1, 1, block_count, 128],
        1.7,
    )?;
    let complete_superblock_keys = runtime.slice(
        &block_keys,
        &[0, 0, 0, 0],
        &[1, 1, full_superblocks * QSA_SUPERBLOCK_BLOCKS, 128],
        &[1, 1, 1, 1],
    )?;
    let (centroids, radii) = compute_superblock_centroids_and_radii(
        runtime,
        &complete_superblock_keys,
        full_superblocks,
        128,
    )?;
    let complete_counts = runtime.array_from_i32(&[129, 132, 135], &[query_count])?;
    Ok(BranchAndBoundProofFixture {
        queries,
        block_keys,
        centroids,
        radii,
        complete_counts,
        block_count,
        kept_count,
        inv_sqrt_d: (128.0_f32).sqrt().recip(),
    })
}

/// Startup GPU capability proof comparing 4-stage convex branch-and-bound QSA
/// against flat `indexer_block_scores_direct` + `topk_block_indices` across
/// full super-blocks, partial trailing blocks, and varied per-query `complete_counts`.
/// Returns `Ok(Some(tg))` with the largest `TG in {1024, 512, 256}` supported
/// by this GPU's `maxTotalThreadsPerThreadgroup` that matches flat QSA bit-exact.
pub(super) fn prove_qsa_branch_and_bound_kernels(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
) -> Result<Option<i32>, MlxRuntimeError> {
    let fixture = build_branch_and_bound_proof_fixture(runtime)?;
    let Some(flat_scores) = kernels.indexer_block_scores_direct(
        runtime,
        &fixture.queries,
        &fixture.block_keys,
        &fixture.complete_counts,
        fixture.block_count,
        fixture.inv_sqrt_d,
    )?
    else {
        return Ok(None);
    };
    let Some(flat_kept) =
        kernels
            .prefill
            .topk_block_indices(runtime, &flat_scores, fixture.kept_count)?
    else {
        return Ok(None);
    };
    let flat_i32 = runtime.astype(&flat_kept, MlxDtype::Int32)?;
    runtime.evaluate_arrays(&[&flat_i32])?;
    let flat_indices = flat_i32.to_vec_i32()?;
    let bnb_inputs = QsaBranchAndBoundInputs {
        queries: &fixture.queries,
        block_keys: &fixture.block_keys,
        superblock_centroids: &fixture.centroids,
        superblock_radii: &fixture.radii,
        complete_counts: &fixture.complete_counts,
        block_count: fixture.block_count,
        kept_block_count: fixture.kept_count,
        inverse_sqrt_head_dimension: fixture.inv_sqrt_d,
    };
    select_proven_indirect_topk_threads(runtime, kernels, &bnb_inputs, &flat_indices)
}

fn select_proven_indirect_topk_threads(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    bnb_inputs: &QsaBranchAndBoundInputs<'_>,
    flat_indices: &[i32],
) -> Result<Option<i32>, MlxRuntimeError> {
    let mut last_error = None;
    for candidate_tg in INDIRECT_TOPK_THREADGROUP_CANDIDATES {
        match prove_branch_and_bound_candidate_tg(
            runtime,
            kernels,
            bnb_inputs,
            flat_indices,
            candidate_tg,
        ) {
            Ok(true) => return Ok(Some(candidate_tg)),
            Ok(false) => {}
            Err(err) => last_error = Some(err),
        }
    }
    match last_error {
        Some(err) => Err(err),
        None => Ok(None),
    }
}

fn prove_branch_and_bound_candidate_tg(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    bnb_inputs: &QsaBranchAndBoundInputs<'_>,
    flat_indices: &[i32],
    candidate_tg: i32,
) -> Result<bool, MlxRuntimeError> {
    let Some(pruned_kept) = kernels.branch_and_bound.select_topk_blocks_with_threads(
        runtime,
        bnb_inputs,
        candidate_tg,
    )?
    else {
        return Ok(false);
    };
    let pruned_i32 = runtime.astype(&pruned_kept, MlxDtype::Int32)?;
    runtime.evaluate_arrays(&[&pruned_i32])?;
    Ok(pruned_i32.to_vec_i32()? == flat_indices)
}

#[cfg(test)]
#[path = "sparse_attention_branch_and_bound_tests.rs"]
mod sparse_attention_branch_and_bound_tests;
