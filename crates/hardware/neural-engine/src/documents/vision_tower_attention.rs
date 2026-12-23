//! Self-attention for the pure-ANE Vision Transformer tower (issue #3470).
//!
//! For large patch buckets (`P > 1024`), materializing the full `[1, H, P, P]`
//! attention score tensor spills Apple Neural Engine SRAM. Partitioning queries
//! into `[tile, P]` blocks computes exact self-attention (each query row's
//! softmax over all keys is independent) while keeping each score tile compact.
//!
//! Real Apple Silicon ANE A/B measurements on 4-block Qwen3.5 ViT shapes
//! (`H = 16, D = 72, hidden = 1152`, `off_ane = 0`, `max_diff = 0.00000`):
//! - `P = 576`: untiled `13.40 ms` vs `tile = 512` `13.36 ms` (`1.00x`)
//! - `P = 1024`: untiled `30.53 ms` vs `tile = 512` `30.97 ms` (`0.99x`, stays untiled)
//! - `P = 2048`: untiled `98.53 ms` vs `tile = 256` `88.75 ms` (`1.11x`) vs `tile = 512` `86.38 ms` (`1.14x`)
//!
//! Transposing `scaled_queries` once from `[1, H, D, P]` to `[1, H, P, D]`
//! puts the query-patch axis on axis 2 instead of the last axis, avoiding both
//! per-tile transposes and the ANE nonzero last-axis slice path (#3467).

use super::mil_graph::{GraphValue, MilGraph};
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

/// Controls whether vision self-attention materializes `[1, H, P, P]` at once
/// or partitions query patches into exact tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionAttentionTiling {
    /// Materialize the full `[1, H, P, P]` score tensor in one matmul.
    Untiled,
    /// Partition query patches into tiles of at most `query_tile_size` whenever
    /// `patch_count > minimum_patch_count` and `patch_count > query_tile_size`.
    QueryTiled {
        minimum_patch_count: usize,
        query_tile_size: usize,
    },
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
    let tile_refs: Vec<&GraphValue> = attended_tiles.iter().collect();
    Ok(graph.concat(&tile_refs, 3)?)
}
