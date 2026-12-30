//! Self-attention for the pure-ANE Vision Transformer tower (issue #3470).
//!
//! For large patch buckets (`P > 1024`), materializing the full `[1, H, P, P]`
//! attention score tensor spills Apple Neural Engine SRAM. Partitioning queries
//! into `[tile, P]` blocks computes exact self-attention (each query row's
//! softmax over all keys is independent) while keeping each score tile compact.
//!
//! Real Apple Silicon ANE A/B measurements (`off_ane = 0`, issue #3482):
//! - **4-block Qwen3.5 ViT (`H = 16, D = 72`, `max_diff = 0.00000`):**
//!   - `P = 576`: untiled `13.26 ms` vs `SplitHead4D` **`10.16 ms` (`1.31x`)**
//!   - `P = 1024`: untiled `30.60 ms` vs `SplitHead4D` **`26.56 ms` (`1.15x`)**
//!   - `P = 2048`: untiled `98.53 ms` vs `QueryTiled(512)` `86.81 ms` (`1.14x`)
//!     vs `SplitHead4D` **`72.15 ms` (`1.37x` vs untiled, `1.20x` vs tiled512)**
//! - **Full 24-block Bonsai-2-2B Vision Tower (`H = 16, D = 72`, `off_ane = 0`):**
//!   - `384x384` (`P = 576`): `QueryTiled` `72.3 ms` (`cos = 0.9949`) vs
//!     `SplitHead4D` **`51.6 ms` (`1.40x`, `cos = 0.9955`)**
//!   - `512x384` (`P = 768` in bucket `1024`): `QueryTiled` `162.2 ms`
//!     (`cos = 0.9970`) vs `SplitHead4D` **`140.5 ms` (`1.15x`, `cos = 0.9971`)**
//!   - Compile / `MLComputePlan` time across 3 buckets: `QueryTiled` `~40 s` vs
//!     `SplitHead4D` `~116 s` (`~2.9x` slower) because unrolling `16` heads × `24`
//!     blocks multiplies the MIL graph op count.
//!
//! `QueryTiled` therefore stays the default to keep compilation and cold-load
//! latency low, while `VisionAttentionTiling::SplitHead4D` is exposed as an
//! opt-in strategy for latency-critical vision bundles.

use super::mil_graph::{GraphValue, MilGraph};
use super::mil_graph_attention::split_head_channel_major_self_attention;
use super::mil_graph_operations::BinaryOperation;
use super::vision_tower::VisionTowerError;

/// Largest patch bucket kept untiled by default. Up to `P = 1024`, the
/// `[1, H, P, P]` score tensor stays SRAM-resident on Apple Neural Engine;
/// above `1024`, query tiling avoids score-matrix SRAM spill.
pub const DEFAULT_VISION_QUERY_TILE_THRESHOLD: usize = 1_024;

/// Default query tile size used when `patch_count > DEFAULT_VISION_QUERY_TILE_THRESHOLD`.
/// Measured 1.14x faster than untiled at `P = 2048` on Qwen3.5 ViT shapes
/// (`86.38 ms` vs `98.53 ms` for 4 blocks, `off_ane = 0`, `max_diff = 0.00000`).
pub const DEFAULT_VISION_QUERY_TILE_SIZE: usize = 512;

/// Target fp16 score-matrix SRAM budget per query tile (`16 MB`) so the live
/// `[1, H, tile, P]` score and softmax-weight pair stays inside Apple Neural
/// Engine's `~32 MB` on-chip SRAM ceiling.
const ADAPTIVE_SRAM_SCORE_BUDGET_BYTES: usize = 16 * 1024 * 1024;
const ADAPTIVE_SRAM_TILE_ALIGNMENT: usize = 64;
const ADAPTIVE_SRAM_MINIMUM_TILE_SIZE: usize = 64;
const ADAPTIVE_SRAM_MAXIMUM_TILE_SIZE: usize = 512;

/// Chooses the query-tile width that keeps `[1, head_count, tile, patch_count]`
/// fp16 attention scores inside [`ADAPTIVE_SRAM_SCORE_BUDGET_BYTES`], or `None`
/// when `patch_count <= DEFAULT_VISION_QUERY_TILE_THRESHOLD` (untiled).
#[must_use]
pub fn adaptive_sram_query_tile_size(head_count: usize, patch_count: usize) -> Option<usize> {
    if patch_count <= DEFAULT_VISION_QUERY_TILE_THRESHOLD || head_count == 0 {
        return None;
    }
    let bytes_per_query_row = head_count.saturating_mul(patch_count).saturating_mul(2);
    if bytes_per_query_row == 0 {
        return None;
    }
    let raw_tile = ADAPTIVE_SRAM_SCORE_BUDGET_BYTES / bytes_per_query_row;
    let clamped = raw_tile.clamp(
        ADAPTIVE_SRAM_MINIMUM_TILE_SIZE,
        ADAPTIVE_SRAM_MAXIMUM_TILE_SIZE,
    );
    let aligned = (clamped / ADAPTIVE_SRAM_TILE_ALIGNMENT) * ADAPTIVE_SRAM_TILE_ALIGNMENT;
    Some(
        aligned
            .max(ADAPTIVE_SRAM_MINIMUM_TILE_SIZE)
            .min(patch_count),
    )
}

/// Controls whether vision self-attention materializes `[1, H, P, P]` at once
/// or partitions query patches into exact tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionAttentionTiling {
    /// Materialize the full `[1, H, P, P]` score tensor in one matmul.
    Untiled,
    /// Automatically keep `P <= 1,024` untiled and size larger buckets so
    /// `[1, H, tile, P]` fp16 score tiles stay within `16 MB` (`<= 32 MB` with
    /// softmax weights inside ANE SRAM): e.g. `tile = 192` at `P = 2,304` and
    /// `tile = 128` at `P = 4,096` for `16`-head Qwen4 ViT.
    AdaptiveSramTiled,
    /// Partition query patches into tiles of at most `query_tile_size` whenever
    /// `patch_count > minimum_patch_count` and `patch_count > query_tile_size`.
    QueryTiled {
        minimum_patch_count: usize,
        query_tile_size: usize,
    },
    /// Per-head 4D channel-major attention (`ml-ane-transformers` layout,
    /// `#3482`): slices each head to `[1, D, 1, P]` and runs channel-axis
    /// `softmax(axis=1)` over `[1, P, 1, P]` scores so each head's score matrix
    /// stays inside ANE SRAM. Faster at runtime (`1.15x-1.40x`) at the cost of
    /// `~2.9x` longer Core ML compile / plan time on 24-block vision towers.
    SplitHead4D,
}

impl Default for VisionAttentionTiling {
    fn default() -> Self {
        Self::QueryTiled {
            minimum_patch_count: DEFAULT_VISION_QUERY_TILE_THRESHOLD,
            query_tile_size: DEFAULT_VISION_QUERY_TILE_SIZE,
        }
    }
}

impl VisionAttentionTiling {
    pub(crate) fn validate(self) -> Result<(), VisionTowerError> {
        if let Self::QueryTiled {
            query_tile_size: 0, ..
        } = self
        {
            return Err(VisionTowerError::InvalidShape {
                reason: "vision attention query_tile_size must be positive",
            });
        }
        Ok(())
    }
}

/// Computes exact scaled dot-product self-attention `[1, H, D, P]` from
/// channel-major `scaled_queries`, `rotated_keys`, and `values` (`[1, H, D, P]`)
/// with additive broadcast mask `attention_mask_4d` (`[1, 1, 1, P]`).
pub(crate) fn attend_vision_heads(
    graph: &mut MilGraph,
    scaled_queries: &GraphValue,
    rotated_keys: &GraphValue,
    values: &GraphValue,
    attention_mask_4d: &GraphValue,
    patch_count: usize,
    tiling: VisionAttentionTiling,
) -> Result<GraphValue, VisionTowerError> {
    tiling.validate()?;
    match tiling {
        VisionAttentionTiling::Untiled => attend_untiled(
            graph,
            scaled_queries,
            rotated_keys,
            values,
            attention_mask_4d,
        ),
        VisionAttentionTiling::AdaptiveSramTiled => {
            let head_count = scaled_queries.dimensions().get(1).copied().unwrap_or(0);
            match adaptive_sram_query_tile_size(head_count, patch_count) {
                Some(query_tile_size) if query_tile_size < patch_count => attend_query_tiled(
                    graph,
                    scaled_queries,
                    rotated_keys,
                    values,
                    attention_mask_4d,
                    patch_count,
                    query_tile_size,
                ),
                _ => attend_untiled(
                    graph,
                    scaled_queries,
                    rotated_keys,
                    values,
                    attention_mask_4d,
                ),
            }
        }
        VisionAttentionTiling::QueryTiled {
            minimum_patch_count,
            query_tile_size,
        } if patch_count <= minimum_patch_count || patch_count <= query_tile_size => {
            attend_untiled(
                graph,
                scaled_queries,
                rotated_keys,
                values,
                attention_mask_4d,
            )
        }
        VisionAttentionTiling::QueryTiled {
            query_tile_size, ..
        } => attend_query_tiled(
            graph,
            scaled_queries,
            rotated_keys,
            values,
            attention_mask_4d,
            patch_count,
            query_tile_size,
        ),
        VisionAttentionTiling::SplitHead4D => Ok(split_head_channel_major_self_attention(
            graph,
            scaled_queries,
            rotated_keys,
            values,
            attention_mask_4d,
        )?),
    }
}

fn attend_untiled(
    graph: &mut MilGraph,
    scaled_queries: &GraphValue,
    rotated_keys: &GraphValue,
    values: &GraphValue,
    attention_mask_4d: &GraphValue,
) -> Result<GraphValue, VisionTowerError> {
    let attention_scores = graph.matmul(scaled_queries, rotated_keys, true, false)?;
    let masked_scores = graph.binary(BinaryOperation::Add, &attention_scores, attention_mask_4d)?;
    let attention_weights = graph.softmax(&masked_scores, 3)?;
    // V is [1, H, D, P] and weights is [1, H, P_q, P_k]; V @ weights^T gives
    // [1, H, D, P_q] directly in channel-major layout with zero transposes.
    Ok(graph.matmul(values, &attention_weights, false, true)?)
}

fn attend_query_tiled(
    graph: &mut MilGraph,
    scaled_queries: &GraphValue,
    rotated_keys: &GraphValue,
    values: &GraphValue,
    attention_mask_4d: &GraphValue,
    patch_count: usize,
    query_tile_size: usize,
) -> Result<GraphValue, VisionTowerError> {
    // One upfront transpose places query patches on axis 2 so every tile slice
    // keeps begin[last] == 0 and avoids per-tile transposes.
    let queries_patch_major = graph.transpose(scaled_queries, &[0, 1, 3, 2])?;
    let mut attended_tiles = Vec::with_capacity(patch_count.div_ceil(query_tile_size));
    let mut tile_offset = 0;
    while tile_offset < patch_count {
        let tile_width = query_tile_size.min(patch_count - tile_offset);
        let query_tile = graph.slice_axis(&queries_patch_major, 2, tile_offset, tile_width)?;
        let tile_scores = graph.matmul(&query_tile, rotated_keys, false, false)?;
        let masked_tile_scores =
            graph.binary(BinaryOperation::Add, &tile_scores, attention_mask_4d)?;
        let tile_weights = graph.softmax(&masked_tile_scores, 3)?;
        attended_tiles.push(graph.matmul(values, &tile_weights, false, true)?);
        tile_offset += tile_width;
    }
    // Reduce tiles via pairwise 2-input concat so large buckets (e.g. P=4096
    // with 32 tiles) never hit ANE's multi-input concat arity wall.
    binary_tree_concat(graph, attended_tiles, 3)
}

fn binary_tree_concat(
    graph: &mut MilGraph,
    mut values: Vec<GraphValue>,
    axis: usize,
) -> Result<GraphValue, VisionTowerError> {
    while values.len() > 1 {
        let mut next_level = Vec::with_capacity(values.len().div_ceil(2));
        let mut pair_iter = values.into_iter();
        while let Some(left) = pair_iter.next() {
            if let Some(right) = pair_iter.next() {
                next_level.push(graph.concat(&[&left, &right], axis)?);
            } else {
                next_level.push(left);
            }
        }
        values = next_level;
    }
    values.pop().ok_or(VisionTowerError::InvalidShape {
        reason: "tiled vision attention produced no tiles",
    })
}
