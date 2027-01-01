//! Incremental single-L2-ball super-block pyramid state (`M = 32` blocks per
//! super-block) for Qwen 4 / Flash-Next exact convex branch-and-bound QSA
//! pruning (issue #3575).
//!
//! Every completed 32-block group (`128` tokens at `compress_ratio = 4`)
//! records its float32 centroid `mu_g` (`[1, 1, G, D]`) and conservative
//! Euclidean ball radius `rho_g = 1.0005 * max_{b in g} ||k_b - mu_g||_2 + 1e-5`
//! (`[1, 1, G, 1]`). Maintaining this incrementally in `GrowingSequence` steps
//! adds ~4.03 bytes/token/layer and triggers at most once every 128 decode
//! tokens so contexts above `16,384` blocks (`64K` tokens) prune ~88%–93.4% of
//! `block_keys` reads with zero index mismatches.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use super::super::growing_sequence::GrowingSequence;
use super::super::request_state::IndexerLayerState;

/// Blocks grouped into one convex branch-and-bound super-block (`32 * 4 = 128` tokens).
pub const QSA_SUPERBLOCK_BLOCKS: i32 = 32;
/// Hardware crossover where `topk_block_indices` (`TG = 1024`, `MAX_REG_STEPS = 4`,
/// `VEC_ITEMS = 4` -> `16,384` blocks = `65,536` tokens) drops out of registers
/// and convex branch-and-bound super-block pruning outperforms flat scanning.
pub const QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS: i32 = 16_384;
/// Multiplicative safety margin covering MLX fast-math square roots and 128-D
/// FMA rounding so Cauchy-Schwarz upper bounds never under-bound a true score.
const BALL_RADIUS_SAFETY_MULTIPLIER: f32 = 1.0005;
const BALL_RADIUS_SAFETY_EPSILON: f32 = 1e-5;

/// Incremental L2-ball super-block metadata paired with `IndexerLayerState::block_keys`.
pub struct IndexerSuperblockPyramid {
    /// `[1, 1, complete_superblocks, d]` float32 mean of each 32-block group.
    pub centroids: GrowingSequence,
    /// `[1, 1, complete_superblocks, 1]` float32 conservative Euclidean radius.
    pub radii: GrowingSequence,
}

impl IndexerSuperblockPyramid {
    pub fn empty(runtime: &MlxRuntime, head_dimension: i32) -> Result<Self, TextExecutionError> {
        Ok(Self {
            centroids: GrowingSequence::empty(
                runtime,
                &[1, 1, 0, head_dimension],
                MlxDtype::Float32,
                2,
            )?,
            radii: GrowingSequence::empty(runtime, &[1, 1, 0, 1], MlxDtype::Float32, 2)?,
        })
    }

    #[must_use]
    pub const fn used_superblocks(&self) -> i32 {
        self.centroids.used_rows()
    }

    pub fn truncate_to_complete_blocks(&mut self, kept_complete_blocks: i32) {
        let kept_superblocks = kept_complete_blocks.max(0) / QSA_SUPERBLOCK_BLOCKS;
        self.centroids.truncate_rows(kept_superblocks);
        self.radii.truncate_rows(kept_superblocks);
    }

    pub fn retained(&self) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            centroids: self.centroids.retained()?,
            radii: self.radii.retained()?,
        })
    }

    pub fn append_storage<'pyramid>(&'pyramid self, arrays: &mut Vec<&'pyramid MlxArray>) {
        arrays.push(self.centroids.storage());
        arrays.push(self.radii.storage());
    }
}

/// Appends float32 centroids and conservative L2 ball radii for any newly
/// completed 32-block groups in `layer_state.block_keys`.
pub fn sync_indexer_superblock_pyramid(
    runtime: &MlxRuntime,
    layer_state: &mut IndexerLayerState,
) -> Result<(), TextExecutionError> {
    let complete_blocks = layer_state.block_keys.used_rows();
    let target_superblocks = complete_blocks / QSA_SUPERBLOCK_BLOCKS;
    if target_superblocks <= 0 {
        return Ok(());
    }
    let head_dimension = layer_state.block_keys.storage().shape()[3];
    let pyramid = match layer_state.superblock_pyramid.as_mut() {
        Some(existing) => existing,
        None => layer_state
            .superblock_pyramid
            .insert(IndexerSuperblockPyramid::empty(runtime, head_dimension)?),
    };
    if pyramid.used_superblocks() > target_superblocks {
        pyramid.truncate_to_complete_blocks(complete_blocks);
    }
    let existing_superblocks = pyramid.used_superblocks();
    if target_superblocks <= existing_superblocks {
        return Ok(());
    }
    let new_superblocks = target_superblocks - existing_superblocks;
    let new_blocks_slice = layer_state.block_keys.slice_rows(
        runtime,
        existing_superblocks * QSA_SUPERBLOCK_BLOCKS,
        target_superblocks * QSA_SUPERBLOCK_BLOCKS,
    )?;
    let (new_centroids, new_radii) = compute_superblock_centroids_and_radii(
        runtime,
        &new_blocks_slice,
        new_superblocks,
        head_dimension,
    )?;
    pyramid.centroids.append(runtime, &new_centroids)?;
    pyramid.radii.append(runtime, &new_radii)?;
    Ok(())
}

/// Extracts `(centroids, radii)` active views from `layer_state` when the
/// completed block count exceeds `QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS`
/// and `sparse_query_count` fits either decode/verify (`1..=8`) or enabled
/// dual-ball prefill (`Q > 8`, issue #3589).
pub(super) fn superblock_views_above_crossover(
    runtime: &MlxRuntime,
    layer_state: &IndexerLayerState,
    complete_block_count: i32,
    sparse_query_count: i32,
    max_direct_query_rows: i32,
    prefill_min_complete_blocks: Option<i32>,
) -> Result<(Option<MlxArray>, Option<MlxArray>), MlxRuntimeError> {
    let query_eligible = if (1..=max_direct_query_rows).contains(&sparse_query_count) {
        complete_block_count > QSA_BRANCH_AND_BOUND_MIN_COMPLETE_BLOCKS
    } else if sparse_query_count > max_direct_query_rows {
        prefill_min_complete_blocks.is_some_and(|min_blocks| complete_block_count > min_blocks)
    } else {
        false
    };
    if !query_eligible {
        return Ok((None, None));
    }
    let Some(pyramid) = layer_state.superblock_pyramid.as_ref() else {
        return Ok((None, None));
    };
    if pyramid.used_superblocks() <= 0 {
        return Ok((None, None));
    }
    Ok((
        Some(pyramid.centroids.used(runtime)?),
        Some(pyramid.radii.used(runtime)?),
    ))
}

/// Computes `[1, 1, superblock_count, head_dimension]` float32 centroids and
/// `[1, 1, superblock_count, 1]` float32 conservative Euclidean radii from
/// `[1, 1, superblock_count * 32, head_dimension]` `block_keys`.
pub fn compute_superblock_centroids_and_radii(
    runtime: &MlxRuntime,
    complete_superblock_keys: &MlxArray,
    superblock_count: i32,
    head_dimension: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let keys_f32 = runtime.astype(complete_superblock_keys, MlxDtype::Float32)?;
    let grouped = runtime.reshape(
        &keys_f32,
        &[
            1,
            1,
            superblock_count,
            QSA_SUPERBLOCK_BLOCKS,
            head_dimension,
        ],
    )?;
    let centroids = runtime.mean_axis(&grouped, 3, false)?;
    let centered = runtime.subtract(&grouped, &runtime.expand_dims(&centroids, 3)?)?;
    let squared_distances =
        runtime.sum_axis(&runtime.multiply(&centered, &centered)?, -1, false)?;
    let euclidean_distances = runtime.sqrt(&squared_distances)?;
    let max_distances = runtime.max_axis(&euclidean_distances, 3, true)?;
    let scaled_radii = runtime.multiply_scalar(&max_distances, BALL_RADIUS_SAFETY_MULTIPLIER)?;
    let conservative_radii = runtime.add(
        &scaled_radii,
        &runtime.array_from_f32(&[BALL_RADIUS_SAFETY_EPSILON], &[1])?,
    )?;
    Ok((centroids, conservative_radii))
}
