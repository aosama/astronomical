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
//! - **Full 27-block Qwen4-35B-A3B ViT (`H = 16, D = 72, hidden = 1,152,
//!   padded_intermediate = 4,352`, real checkpoint weights vs MLX GPU BF16,
//!   `off_ane = 0`, `non_finite = 0`, issue #3799):**
//!   - `256×256` / `384×384` / `512×384` (`1,024p` bucket): `169.7–176.6 ms` →
//!     **`141.6–147.1 ms` (`1.19x–1.21x`, `cos = 0.9945–0.9990`)**
//!   - `768×512` / `768×768` (`2,304p` bucket): `657.3–662.3 ms` →
//!     **`456.5–459.4 ms` (`1.44x`, `cos = 0.9959–0.9966`)**
//!   - `1024×1024` (`4,096p` bucket): `1,984.8 ms` →
//!     **`1,299.5 ms` (`1.53x`, `-685 ms/image`, `cos = 0.9905`)**
//!   - One-time 3-bucket cold compile + placement check: `170.9 s` → `294.8 s`
//!     (amortized by `astro_neural_engine_program_cache` and idle prewarming).
//! - **2-block Qwen4 ViT attention shootout at `P = 4,096` (`off_ane = 0`, #3799):**
//!   - `QueryTiled(512)` `151.1–157.3 ms`, `CoreMl8Sdpa` `401.7 ms` (`0.38x`,
//!     also rejects multifunction `BLOBFILE` packages on ANE), `OnlineSoftmaxFlashTiled`
//!     `147.9 ms` (`1.02x`), `AdaptiveSramTiled(128)` `147.3 ms` (`1.03x`),
//!     `BatchedChannelSoftmax` `132.2 ms` (`1.14x`), `SplitHead4D` `116.3–117.9 ms`
//!     (`1.30x–1.33x`), **`SplitHead4dQueryTiled(2048)`** `104.9–105.0 ms` (`1.45x–1.50x`).
//!   - `DynamicW8A8` (`105.0 ms`) and `Lut4` (`104.0 ms`) matched `DenseFp16`
//!     (`104.3 ms`) within `0.3%` at `4,096p`, proving self-attention dominates.
//!
//! `QueryTiled` remains `VisionAttentionTiling::default()` for low-level MIL
//! callers, while `SplitHead4dQueryTiled` (`tile = 2,048`) is the default for
//! `package-qwen-ane-vision` (`#3799`).

use super::mil_graph::{GraphValue, MilGraph};
use super::mil_graph_attention::split_head_channel_major_self_attention;
use super::mil_graph_operations::BinaryOperation;
use super::vision_tower::VisionTowerError;
use super::vision_tower_flash_attention::attend_split_head_4d_query_tiled;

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

/// Default per-head query tile width for [`VisionAttentionTiling::SplitHead4dQueryTiled`].
/// At `P = 4,096`, `[1, 4096, 1, 2048]` fp16 is `16 MiB` scores (`2` tiles/head),
/// matching `QueryTiled(512)` compile time (`3.25 s` vs `3.22 s`) while running
/// `1.45x–1.50x` faster at `4,096p` and `1.42x` faster at `2,304p` on ANE (`#3799`).
pub const DEFAULT_SPLIT_HEAD_4D_QUERY_TILE_SIZE: usize = 2_048;

/// Controls whether vision self-attention materializes `[1, H, P, P]` at once
/// or partitions query/key patches or heads to stay inside ANE SRAM.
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
    /// Per-head `BC1S` channel-axis `softmax(axis = 1)` with contiguous-`D`
    /// query tiling for large buckets (`P > minimum_patch_count`, `#3799`).
    SplitHead4dQueryTiled {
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
    /// Default SRAM-safe per-head query-tiled strategy (`P > 1,024`, `tile = 2,048`).
    #[must_use]
    pub const fn split_head_4d_query_tiled_default() -> Self {
        Self::SplitHead4dQueryTiled {
            minimum_patch_count: DEFAULT_VISION_QUERY_TILE_THRESHOLD,
            query_tile_size: DEFAULT_SPLIT_HEAD_4D_QUERY_TILE_SIZE,
        }
    }

    pub(crate) fn validate(self) -> Result<(), VisionTowerError> {
        match self {
            Self::QueryTiled {
                query_tile_size: 0, ..
            }
            | Self::SplitHead4dQueryTiled {
                query_tile_size: 0, ..
            } => Err(VisionTowerError::InvalidShape {
                reason: "vision attention query_tile_size must be positive",
            }),
            _ => Ok(()),
        }
    }
}

/// Shared unscaled or scaled `[1, H, D, P]` Q/K/V and `[1, 1, 1, P]` mask
/// inputs threaded across vision self-attention implementations.
#[derive(Clone, Copy)]
pub(crate) struct VisionAttentionInputs<'graph> {
    pub(crate) queries: &'graph GraphValue,
    pub(crate) keys: &'graph GraphValue,
    pub(crate) values: &'graph GraphValue,
    pub(crate) attention_mask_4d: &'graph GraphValue,
    pub(crate) patch_count: usize,
}

/// Computes exact scaled dot-product self-attention `[1, H, D, P]` from
/// unscaled channel-major `rotated_queries`, `rotated_keys`, and `values`
/// (`[1, H, D, P]`) with additive broadcast mask `attention_mask_4d`
/// (`[1, 1, 1, P]`).
pub(crate) fn attend_vision_heads(
    graph: &mut MilGraph,
    inputs: VisionAttentionInputs<'_>,
    attention_scale: f32,
    tiling: VisionAttentionTiling,
) -> Result<GraphValue, VisionTowerError> {
    tiling.validate()?;
    let scaled_queries = graph.scale(inputs.queries, attention_scale)?;
    let scaled_inputs = VisionAttentionInputs {
        queries: &scaled_queries,
        ..inputs
    };
    attend_scaled_vision_heads(graph, scaled_inputs, tiling)
}

fn attend_scaled_vision_heads(
    graph: &mut MilGraph,
    inputs: VisionAttentionInputs<'_>,
    tiling: VisionAttentionTiling,
) -> Result<GraphValue, VisionTowerError> {
    match tiling {
        VisionAttentionTiling::Untiled => attend_untiled(graph, inputs),
        VisionAttentionTiling::AdaptiveSramTiled => {
            let head_count = inputs.queries.dimensions().get(1).copied().unwrap_or(0);
            match adaptive_sram_query_tile_size(head_count, inputs.patch_count) {
                Some(query_tile_size) if query_tile_size < inputs.patch_count => {
                    attend_query_tiled(graph, inputs, query_tile_size)
                }
                _ => attend_untiled(graph, inputs),
            }
        }
        VisionAttentionTiling::QueryTiled {
            minimum_patch_count,
            query_tile_size,
        } if inputs.patch_count <= minimum_patch_count || inputs.patch_count <= query_tile_size => {
            attend_untiled(graph, inputs)
        }
        VisionAttentionTiling::QueryTiled {
            query_tile_size, ..
        } => attend_query_tiled(graph, inputs, query_tile_size),
        VisionAttentionTiling::SplitHead4D => attend_split_head_untiled(graph, inputs),
        VisionAttentionTiling::SplitHead4dQueryTiled {
            minimum_patch_count,
            query_tile_size,
        } if inputs.patch_count <= minimum_patch_count || inputs.patch_count <= query_tile_size => {
            attend_split_head_untiled(graph, inputs)
        }
        VisionAttentionTiling::SplitHead4dQueryTiled {
            query_tile_size, ..
        } => attend_split_head_4d_query_tiled(graph, inputs, query_tile_size),
    }
}

fn attend_split_head_untiled(
    graph: &mut MilGraph,
    inputs: VisionAttentionInputs<'_>,
) -> Result<GraphValue, VisionTowerError> {
    Ok(split_head_channel_major_self_attention(
        graph,
        inputs.queries,
        inputs.keys,
        inputs.values,
        inputs.attention_mask_4d,
    )?)
}

fn attend_untiled(
    graph: &mut MilGraph,
    inputs: VisionAttentionInputs<'_>,
) -> Result<GraphValue, VisionTowerError> {
    let attention_scores = graph.matmul(inputs.queries, inputs.keys, true, false)?;
    let masked_scores = graph.binary(
        BinaryOperation::Add,
        &attention_scores,
        inputs.attention_mask_4d,
    )?;
    let attention_weights = graph.softmax(&masked_scores, 3)?;
    // V is [1, H, D, P] and weights is [1, H, P_q, P_k]; V @ weights^T gives
    // [1, H, D, P_q] directly in channel-major layout with zero transposes.
    Ok(graph.matmul(inputs.values, &attention_weights, false, true)?)
}

fn attend_query_tiled(
    graph: &mut MilGraph,
    inputs: VisionAttentionInputs<'_>,
    query_tile_size: usize,
) -> Result<GraphValue, VisionTowerError> {
    // One upfront transpose places query patches on axis 2 so every tile slice
    // keeps begin[last] == 0 and avoids per-tile transposes.
    let queries_patch_major = graph.transpose(inputs.queries, &[0, 1, 3, 2])?;
    let mut attended_tiles = Vec::with_capacity(inputs.patch_count.div_ceil(query_tile_size));
    for (tile_offset, tile_width) in tile_ranges(inputs.patch_count, query_tile_size) {
        let query_tile = graph.slice_axis(&queries_patch_major, 2, tile_offset, tile_width)?;
        let tile_scores = graph.matmul(&query_tile, inputs.keys, false, false)?;
        let masked_tile_scores =
            graph.binary(BinaryOperation::Add, &tile_scores, inputs.attention_mask_4d)?;
        let tile_weights = graph.softmax(&masked_tile_scores, 3)?;
        attended_tiles.push(graph.matmul(inputs.values, &tile_weights, false, true)?);
    }
    // Reduce tiles via pairwise 2-input concat so large buckets (e.g. P=4096
    // with 32 tiles) never hit ANE's multi-input concat arity wall.
    binary_tree_concat(graph, attended_tiles, 3)
}

/// Yields `(offset, width)` pairs partitioning `total_length` into contiguous
/// tiles of at most `tile_size`.
pub(crate) fn tile_ranges(
    total_length: usize,
    tile_size: usize,
) -> impl Iterator<Item = (usize, usize)> {
    (0..total_length)
        .step_by(tile_size)
        .map(move |offset| (offset, tile_size.min(total_length - offset)))
}

pub(crate) fn binary_tree_concat(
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
