//! CoreML8 (`iOS18`) native `scaled_dot_product_attention` MIL operation and
//! split-head 4D channel-major attention helper (`#3482`).
//!
//! Exposes:
//! - [`MilGraph::scaled_dot_product_attention`] — typed builder for CoreML8's
//!   `scaled_dot_product_attention(query, key, value, attn_mask)` op, validating
//!   rank, batch/head/embedding dimensions, and ANE shape limits.
//! - [`split_head_channel_major_self_attention`] — `ml-ane-transformers` style
//!   per-head `[1, D, 1, P]` self-attention with channel-axis `softmax(dim=1)`.
//!
//! # Measured Apple Silicon ANE Attention Findings (`off_ane = 0`, issue #3482)
//!
//! - **Vision Tower Self-Attention (`H = 16, D = 72`, isolated, 4-block & 24-block ViT):**
//!   - `P = 576`: isolated manual `1.645 ms` vs `coreml8_sdpa` `1.309 ms` vs
//!     `split_head_4d` **`0.575 ms` (`2.86x`)**; 4-block ViT **`13.26 -> 10.16 ms` (`1.31x`)**;
//!     24-block Bonsai-2-2B ViT **`72.3 -> 51.6 ms` (`1.40x`, `cos = 0.9955`)**.
//!   - `P = 1024`: isolated manual `3.810 ms` vs `coreml8_sdpa` `3.409 ms` vs
//!     `split_head_4d` **`2.785 ms` (`1.37x`)**; 4-block ViT **`30.60 -> 26.56 ms` (`1.15x`)**;
//!     24-block Bonsai-2-2B ViT (`P = 768` in bucket `1024`) **`162.2 -> 140.5 ms` (`1.15x`)**.
//!   - `P = 2048`: isolated untiled `17.051 ms` vs `tiled512` `14.089 ms` vs
//!     `coreml8_sdpa` `14.315 ms` vs `split_head_4d` **`10.456 ms` (`1.63x` vs untiled)**;
//!     4-block ViT **`86.81 -> 72.15 ms` (`1.20x` vs tiled512, `max_diff = 0.00000`)**.
//!   - Trade-off: unrolling 16 heads across 24 blocks increases Core ML compile /
//!     `MLComputePlan` time `~2.9x` (`~40 s -> ~116 s` across 3 buckets), so
//!     `VisionAttentionTiling::SplitHead4D` is exposed as opt-in.
//! - **Bonsai-2-2B GQA Attention (`Q = 16, KV = 4, D = 128, S = 8192`):**
//!   - Isolated (without KV concat): `W = 1` manual `0.908 ms` vs `split_head_4d`
//!     `0.587 ms` vs `coreml8_sdpa` **`0.519 ms` (`1.75x`, `max_diff = 0.00014`)**;
//!     `W = 128` manual `4.536 ms` vs `split_head_4d` `4.191 ms` vs
//!     `coreml8_sdpa` **`3.553 ms` (`1.28x`, `max_diff = 0.00015`)**.
//!   - **Real 24-layer stateful decoder (`W = 1`)**: wiring `coreml8_sdpa` into
//!     `causal_attention.rs` **regressed** decode **`45.5 -> 42.7 tok/s` (`-6.5%`)**
//!     because `concat([context_kv, new_kv])` copies `16 MiB` of KV state per
//!     layer (`96 MiB/token` across 6 layers), whereas the manual GQA path never
//!     copies `context.keys`/`context.values` (computing context scores directly
//!     and concatenating only tiny scores). `causal_attention.rs` therefore keeps
//!     the zero-copy manual GQA path, while `scaled_dot_product_attention` stays
//!     available for non-concatenated callers.

use super::ane_preflight::{matmul_mac_count, validate_tensor_shape_for_ane};
use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_operations::BinaryOperation;
use super::mil_graph_shapes::{GraphShapeError, broadcast_dimensions};

const SDPA_OP_NAME: &str = "scaled_dot_product_attention";

impl MilGraph {
    /// Emits CoreML8's native `scaled_dot_product_attention(query, key, value, attn_mask)`.
    ///
    /// Shapes follow PyTorch / CoreML8 (`iOS18/transformers.py`):
    /// - `query`: `[B..., L, E]`
    /// - `key`: `[B..., S, E]`
    /// - `value`: `[B..., S, EV]`
    /// - `attn_mask` (optional): additive fp16 mask broadcastable to `[B..., L, S]`
    /// - output: `[B..., L, EV]`
    pub fn scaled_dot_product_attention(
        &mut self,
        query: &GraphValue,
        key: &GraphValue,
        value: &GraphValue,
        attn_mask: Option<&GraphValue>,
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions = validate_sdpa_shapes(
            query.dimensions(),
            key.dimensions(),
            value.dimensions(),
            attn_mask,
        )?;
        validate_tensor_shape_for_ane(SDPA_OP_NAME, &output_dimensions)?;

        let q_dims = query.dimensions();
        let k_dims = key.dimensions();
        let rank = q_dims.len();
        let mut score_dims = q_dims[..rank - 2].to_vec();
        score_dims.push(q_dims[rank - 2]);
        score_dims.push(k_dims[rank - 2]);
        self.record_matmul_macs(matmul_mac_count(q_dims, &score_dims, false));

        let mut args = vec![
            ("query", query.name()),
            ("key", key.name()),
            ("value", value.name()),
        ];
        if let Some(mask) = attn_mask {
            args.push(("attn_mask", mask.name()));
        }
        Ok(self.emit(SDPA_OP_NAME, &args, query.data_type(), output_dimensions))
    }
}

/// Computes `ml-ane-transformers` split-head 4D channel-major self-attention
/// over `scaled_queries`, `keys`, and `values` shaped `[1, H, D, P]` with
/// additive mask `attention_mask_4d` shaped `[1, 1, 1, P]`, returning
/// `[1, H, D, P]`.
///
/// Each head slices its own `[1, D, 1, P]` tensor and computes `[1, P, 1, P]`
/// scores with channel-axis `softmax(axis=1)` before concatenating back across
/// heads, keeping one head's score matrix compact inside ANE SRAM.
pub fn split_head_channel_major_self_attention(
    graph: &mut MilGraph,
    scaled_queries: &GraphValue,
    keys: &GraphValue,
    values: &GraphValue,
    attention_mask_4d: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    let q_dims = scaled_queries.dimensions();
    if q_dims.len() != 4 || q_dims != keys.dimensions() || q_dims != values.dimensions() {
        return Err(MilGraphError::Shape(GraphShapeError::Mismatch {
            operation: "split_head_channel_major_self_attention".to_owned(),
            detail: format!(
                "expected matching rank-4 [1, H, D, P] Q/K/V, got Q={q_dims:?} K={:?} V={:?}",
                keys.dimensions(),
                values.dimensions()
            ),
        }));
    }
    let head_count = q_dims[1];
    let head_dim = q_dims[2];
    let patch_count = q_dims[3];
    // Channel-axis mask `[1, P, 1, 1]` broadcasts across the query spatial axis `P`.
    let mask_channel_major = graph.reshape(attention_mask_4d, &[1, patch_count, 1, 1])?;

    let mut head_outputs = Vec::with_capacity(head_count);
    for head_index in 0..head_count {
        head_outputs.push(attend_one_channel_major_head(
            graph,
            (scaled_queries, keys, values),
            &mask_channel_major,
            head_index,
            (head_dim, patch_count),
        )?);
    }
    let head_refs: Vec<&GraphValue> = head_outputs.iter().collect();
    graph.concat(&head_refs, 1)
}

fn attend_one_channel_major_head(
    graph: &mut MilGraph,
    (scaled_queries, keys, values): (&GraphValue, &GraphValue, &GraphValue),
    mask_channel_major: &GraphValue,
    head_index: usize,
    (head_dim, patch_count): (usize, usize),
) -> Result<GraphValue, MilGraphError> {
    let q_head = graph.slice_axis(scaled_queries, 1, head_index, 1)?;
    let k_head = graph.slice_axis(keys, 1, head_index, 1)?;
    let v_head = graph.slice_axis(values, 1, head_index, 1)?;
    // `[1, 1, D, P]` -> `[D, P]`; `k^T @ q` gives `[P_k, P_q]`.
    let q_2d = graph.reshape(&q_head, &[head_dim, patch_count])?;
    let k_2d = graph.reshape(&k_head, &[head_dim, patch_count])?;
    let v_2d = graph.reshape(&v_head, &[head_dim, patch_count])?;
    let scores_2d = graph.matmul(&k_2d, &q_2d, true, false)?;
    let scores_4d = graph.reshape(&scores_2d, &[1, patch_count, 1, patch_count])?;
    let masked_4d = graph.binary(BinaryOperation::Add, &scores_4d, mask_channel_major)?;
    let weights_4d = graph.softmax(&masked_4d, 1)?;
    let weights_2d = graph.reshape(&weights_4d, &[patch_count, patch_count])?;
    let attended_2d = graph.matmul(&v_2d, &weights_2d, false, false)?;
    graph.reshape(&attended_2d, &[1, 1, head_dim, patch_count])
}

fn validate_sdpa_shapes(
    q_dims: &[usize],
    k_dims: &[usize],
    v_dims: &[usize],
    attn_mask: Option<&GraphValue>,
) -> Result<Vec<usize>, MilGraphError> {
    let rank = q_dims.len();
    if rank < 3 || k_dims.len() != rank || v_dims.len() != rank {
        return Err(MilGraphError::Shape(GraphShapeError::Mismatch {
            operation: SDPA_OP_NAME.to_owned(),
            detail: format!(
                "query/key/value must share rank >= 3, got Q={q_dims:?} K={k_dims:?} V={v_dims:?}"
            ),
        }));
    }
    let batch_dims = &q_dims[..rank - 2];
    if &k_dims[..rank - 2] != batch_dims || &v_dims[..rank - 2] != batch_dims {
        return Err(MilGraphError::Shape(GraphShapeError::Mismatch {
            operation: SDPA_OP_NAME.to_owned(),
            detail: format!(
                "leading batch/head dimensions must match, got Q={q_dims:?} K={k_dims:?} V={v_dims:?}"
            ),
        }));
    }
    let query_len = q_dims[rank - 2];
    let embed_dim = q_dims[rank - 1];
    let key_len = k_dims[rank - 2];
    if k_dims[rank - 1] != embed_dim || v_dims[rank - 2] != key_len {
        return Err(MilGraphError::Shape(GraphShapeError::Mismatch {
            operation: SDPA_OP_NAME.to_owned(),
            detail: format!(
                "expected key [.., S, {embed_dim}] and value [.., {key_len}, EV], got K={k_dims:?} V={v_dims:?}"
            ),
        }));
    }
    if let Some(mask) = attn_mask {
        let mut score_shape = batch_dims.to_vec();
        score_shape.push(query_len);
        score_shape.push(key_len);
        let broadcast = broadcast_dimensions(SDPA_OP_NAME, &score_shape, mask.dimensions())?;
        if broadcast != score_shape {
            return Err(MilGraphError::Shape(GraphShapeError::NotBroadcastable {
                operation: SDPA_OP_NAME.to_owned(),
                left: score_shape,
                right: mask.dimensions().to_vec(),
            }));
        }
    }
    let mut output_dimensions = batch_dims.to_vec();
    output_dimensions.push(query_len);
    output_dimensions.push(v_dims[rank - 1]);
    Ok(output_dimensions)
}

#[cfg(test)]
#[path = "mil_graph_attention_tests.rs"]
mod tests;
