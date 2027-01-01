//! Pure Apple Neural Engine high-patch self-attention for Vision Transformers
//! (`#3799`).
//!
//! [`attend_split_head_4d_query_tiled`] combines `ml-ane-transformers` per-head
//! `BC1S` channel-axis `softmax(axis = 1)` with SRAM-safe query tiling and
//! contiguous-`head_dim` `[P, D]` layouts for both `Q` and `K`.
//!
//! Measured on real 27-block Qwen4-35B-A3B ViT weights (`H = 16, D = 72,
//! hidden = 1,152, padded_intermediate = 4,352`, `off_ane = 0`, `non_finite = 0`):
//! - `P = 4,096`, `tile = 2,048` (`16 MiB` scores): **`1,299.5 ms`** vs
//!   `QueryTiled(512)` `1,984.8 ms` (**`1.53×`** faster, `-685 ms/image`, `cos = 0.9905`).
//! - `P = 2,304`, `tile = 2,048`: **`456.5–459.4 ms`** vs `657.3–662.3 ms`
//!   (**`1.44×`** faster, `cos = 0.9959–0.9966`).
//! - `P = 1,024` (untiled `SplitHead4D`): **`141.6–147.1 ms`** vs
//!   `169.7–176.6 ms` (**`1.19×–1.21×`** faster, `cos = 0.9945–0.9990`).
//! - Alternatives measured and pruned from production (`#3799`):
//!   - CoreML8 `ios18.scaled_dot_product_attention`: `401.7 ms` (`0.38×`,
//!     `2.66×` slower, and CoreML8 rejects `BLOBFILE` + SDPA inside
//!     multifunction `.mlpackage` bundles on `CpuAndNeuralEngine`).
//!   - 2D online-softmax FlashAttention in FP16 MIL (`512 × 512`): `147.9 ms`
//!     (`1.02×` at `4.4×` compile cost).
//!   - Batched `[16, 4096, 1, tile]` channel-axis softmax: `132.2 ms` (`1.14×`,
//!     beaten by `B = 1` per-head `BC1S`).
//!   - Zero-transpose divisible-tile `Q` reshape (`matmul(K, Q_tile, true, false)`):
//!     regressed `+12%` (`117.2 ms` at `4,096p`, `41.2 ms` at `2,304p`) because
//!     leaving `D = 72` strided hurts ANE's dynamic dot-product contraction.

use super::mil_graph::{GraphValue, MilGraph};
use super::mil_graph_operations::BinaryOperation;
use super::vision_tower::VisionTowerError;
use super::vision_tower_attention::{VisionAttentionInputs, binary_tree_concat, tile_ranges};

/// Per-head `BC1S` channel-axis `softmax(axis = 1)` self-attention tiled along
/// the query patch axis so each `[1, P, 1, tile]` score tensor stays well
/// inside ANE's `~32 MiB` on-chip SRAM (`16 MiB` live at `P = 4,096, tile = 2,048`).
///
/// Upfront transposes put `head_dim` (`D = 72`) contiguous on the last axis for
/// both `Q` and `K` (`[1, H, P, D]`), which also keeps every query-tile slice
/// on axis 2 (`begin[last] == 0`, M1–M6 safe) and accelerates ANE's dot-product
/// contraction `K [P, D] @ Q_tile [tile, D]^T` (`transpose_x = false, transpose_y = true`).
pub(crate) fn attend_split_head_4d_query_tiled(
    graph: &mut MilGraph,
    inputs: VisionAttentionInputs<'_>,
    query_tile_size: usize,
) -> Result<GraphValue, VisionTowerError> {
    let query_dims = inputs.queries.dimensions();
    let head_count = query_dims[1];
    let head_dim = query_dims[2];
    let queries_bhsd = graph.transpose(inputs.queries, &[0, 1, 3, 2])?;
    let keys_bhsd = graph.transpose(inputs.keys, &[0, 1, 3, 2])?;
    let mask_channel_major =
        graph.reshape(inputs.attention_mask_4d, &[1, inputs.patch_count, 1, 1])?;

    let mut head_outputs = Vec::with_capacity(head_count);
    for head_index in 0..head_count {
        head_outputs.push(attend_one_split_head_query_tiled(
            graph,
            (&queries_bhsd, &keys_bhsd, inputs.values),
            &mask_channel_major,
            head_index,
            (head_dim, inputs.patch_count, query_tile_size),
        )?);
    }
    binary_tree_concat(graph, head_outputs, 1)
}

fn attend_one_split_head_query_tiled(
    graph: &mut MilGraph,
    (queries_bhsd, keys_bhsd, values): (&GraphValue, &GraphValue, &GraphValue),
    mask_channel_major: &GraphValue,
    head_index: usize,
    (head_dim, patch_count, query_tile_size): (usize, usize, usize),
) -> Result<GraphValue, VisionTowerError> {
    let q_head_bhsd = graph.slice_axis(queries_bhsd, 1, head_index, 1)?;
    let k_head_bhsd = graph.slice_axis(keys_bhsd, 1, head_index, 1)?;
    let v_head_4d = graph.slice_axis(values, 1, head_index, 1)?;
    let k_head_2d = graph.reshape(&k_head_bhsd, &[patch_count, head_dim])?;
    let v_head_2d = graph.reshape(&v_head_4d, &[head_dim, patch_count])?;

    let mut tile_outputs = Vec::with_capacity(patch_count.div_ceil(query_tile_size));
    for (query_offset, tile_width) in tile_ranges(patch_count, query_tile_size) {
        let q_tile_4d = graph.slice_axis(&q_head_bhsd, 2, query_offset, tile_width)?;
        let q_tile_2d = graph.reshape(&q_tile_4d, &[tile_width, head_dim])?;
        let scores_2d = graph.matmul(&k_head_2d, &q_tile_2d, false, true)?;
        tile_outputs.push(attend_split_head_scores_2d(
            graph,
            &scores_2d,
            &v_head_2d,
            mask_channel_major,
            (head_dim, patch_count, tile_width),
        )?);
    }
    binary_tree_concat(graph, tile_outputs, 3)
}

fn attend_split_head_scores_2d(
    graph: &mut MilGraph,
    scores_2d: &GraphValue,
    v_head_2d: &GraphValue,
    mask_channel_major: &GraphValue,
    (head_dim, patch_count, tile_width): (usize, usize, usize),
) -> Result<GraphValue, VisionTowerError> {
    let scores_4d = graph.reshape(scores_2d, &[1, patch_count, 1, tile_width])?;
    let masked_4d = graph.binary(BinaryOperation::Add, &scores_4d, mask_channel_major)?;
    let weights_4d = graph.softmax(&masked_4d, 1)?;
    let weights_2d = graph.reshape(&weights_4d, &[patch_count, tile_width])?;
    let attended_2d = graph.matmul(v_head_2d, &weights_2d, false, false)?;
    Ok(graph.reshape(&attended_2d, &[1, 1, head_dim, tile_width])?)
}
