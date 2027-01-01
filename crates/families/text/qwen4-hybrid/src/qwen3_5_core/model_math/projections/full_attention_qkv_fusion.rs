//! Load-time `q_proj` de-interleaving and `[q_queries; k; v; index_qk; q_gate]`
//! sibling projection fusion for Qwen3.5 / Qwen4 full-attention layers (#3687).
//!
//! Qwen stores `q_proj` per-head interleaved (`H_Q × [D query | D gate]`).
//! De-interleaving it once at load time into contiguous leading `q_queries` and
//! trailing `q_gate` preserves single-launch `QuantizedMatmul` on `T = 1`
//! decode and `W = 16` verification while letting concurrent ANE `q_gate`
//! overlap project a zero-copy `[0..q+k+v+index_qk]` prefix view on GPU.

use model_primitives::affine_concatenation::{
    deinterleave_rows_by_head_halves, deinterleaved_query_head_count,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::fused_projections::{FusedFullAttentionQkv, concatenate_bound_projections};
use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AffineWeights, Qwen3_5FullAttentionWeights,
};
use crate::qwen3_5_core::model_math::dense_projection::{
    Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};

pub(super) fn fuse_full_attention_qkv(
    runtime: &MlxRuntime,
    full: &mut Qwen3_5FullAttentionWeights,
    mut indexer_query_key_projection: Option<&mut Qwen3_5DenseProjection>,
) -> Result<Option<u64>, MlxRuntimeError> {
    let head_dim = full
        .query_normalization_weight
        .shape()
        .first()
        .copied()
        .unwrap_or(0);
    if let Some((q_only, q_gate)) =
        try_deinterleave_query_and_gate(runtime, &full.query_projection, head_dim)?
        && let Some(added_bytes) = try_fuse_qkv_projections(
            runtime,
            full,
            Some((&q_only, &q_gate)),
            indexer_query_key_projection.as_deref_mut(),
        )?
    {
        return Ok(Some(added_bytes));
    }
    try_fuse_qkv_projections(runtime, full, None, indexer_query_key_projection)
}

fn try_fuse_qkv_projections(
    runtime: &MlxRuntime,
    full: &mut Qwen3_5FullAttentionWeights,
    deinterleaved: Option<(&Qwen3_5DenseProjection, &Qwen3_5DenseProjection)>,
    indexer_query_key_projection: Option<&mut Qwen3_5DenseProjection>,
) -> Result<Option<u64>, MlxRuntimeError> {
    let q_lead = deinterleaved.map_or(&full.query_projection, |(q_only, _)| q_only);
    let gate_tail = deinterleaved.map(|(_, q_gate)| q_gate);
    let gate_suffix = if gate_tail.is_some() { "+gate" } else { "" };
    if let Some(indexer_qk) = indexer_query_key_projection {
        let mut list = vec![
            q_lead,
            &full.key_projection,
            &full.value_projection,
            indexer_qk,
        ];
        if let Some(gate) = gate_tail {
            list.push(gate);
        }
        let fused_name = format!(
            "{}+k+v+index_qk{gate_suffix}",
            full.query_projection.module_name
        );
        if let Some((combined, widths, added_padding_bytes)) =
            concatenate_bound_projections(runtime, &fused_name, &list)?
        {
            mark_full_attention_fused(full, Some(indexer_qk));
            full.fused_qkv_projection = Some(FusedFullAttentionQkv {
                combined,
                query_width: widths[0],
                key_width: widths[1],
                value_width: widths[2],
                indexer_qk_width: widths[3],
                output_gate_width: widths.get(4).copied().unwrap_or(0),
            });
            return Ok(Some(added_padding_bytes));
        }
    }
    let mut list = vec![q_lead, &full.key_projection, &full.value_projection];
    if let Some(gate) = gate_tail {
        list.push(gate);
    }
    let fused_name = format!("{}+k+v{gate_suffix}", full.query_projection.module_name);
    let Some((combined, widths, added_padding_bytes)) =
        concatenate_bound_projections(runtime, &fused_name, &list)?
    else {
        return Ok(None);
    };
    mark_full_attention_fused(full, None);
    full.fused_qkv_projection = Some(FusedFullAttentionQkv {
        combined,
        query_width: widths[0],
        key_width: widths[1],
        value_width: widths[2],
        indexer_qk_width: 0,
        output_gate_width: widths.get(3).copied().unwrap_or(0),
    });
    Ok(Some(added_padding_bytes))
}

fn mark_full_attention_fused(
    full: &mut Qwen3_5FullAttentionWeights,
    indexer_qk: Option<&mut Qwen3_5DenseProjection>,
) {
    full.query_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    full.key_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    full.value_projection.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    if let Some(indexer) = indexer_qk {
        indexer.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    }
}

fn try_deinterleave_query_and_gate(
    runtime: &MlxRuntime,
    query_projection: &Qwen3_5DenseProjection,
    head_dim: i32,
) -> Result<Option<(Qwen3_5DenseProjection, Qwen3_5DenseProjection)>, MlxRuntimeError> {
    let Qwen3_5ProjectionStorage::Bound(weights) = &query_projection.storage else {
        return Ok(None);
    };
    let (query_weights, gate_weights) = match weights {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size,
            quantization_bits,
        } => {
            let total_rows = packed_weight.shape().first().copied().unwrap_or(0);
            let Some(query_heads) = deinterleaved_query_head_count(total_rows, head_dim) else {
                return Ok(None);
            };
            let (q_w, g_w) =
                deinterleave_rows_by_head_halves(runtime, packed_weight, query_heads, head_dim)?;
            let (q_s, g_s) = deinterleave_rows_by_head_halves(
                runtime,
                quantization_scales,
                query_heads,
                head_dim,
            )?;
            let (q_b, g_b) = deinterleave_rows_by_head_halves(
                runtime,
                quantization_biases,
                query_heads,
                head_dim,
            )?;
            (
                Qwen3_5AffineWeights::Quantized {
                    packed_weight: q_w,
                    quantization_scales: q_s,
                    quantization_biases: q_b,
                    quantization_group_size: *quantization_group_size,
                    quantization_bits: *quantization_bits,
                },
                Qwen3_5AffineWeights::Quantized {
                    packed_weight: g_w,
                    quantization_scales: g_s,
                    quantization_biases: g_b,
                    quantization_group_size: *quantization_group_size,
                    quantization_bits: *quantization_bits,
                },
            )
        }
        Qwen3_5AffineWeights::Unquantized { weight } => {
            let total_rows = weight.shape().first().copied().unwrap_or(0);
            let Some(query_heads) = deinterleaved_query_head_count(total_rows, head_dim) else {
                return Ok(None);
            };
            let (q_w, g_w) =
                deinterleave_rows_by_head_halves(runtime, weight, query_heads, head_dim)?;
            (
                Qwen3_5AffineWeights::Unquantized { weight: q_w },
                Qwen3_5AffineWeights::Unquantized { weight: g_w },
            )
        }
    };
    let queries_proj = Qwen3_5DenseProjection::named(
        &format!("{}.queries", query_projection.module_name),
        query_weights,
    );
    let gate_proj = Qwen3_5DenseProjection::named(
        &format!("{}.gate", query_projection.module_name),
        gate_weights,
    );
    Ok(Some((queries_proj, gate_proj)))
}

#[cfg(test)]
#[path = "full_attention_qkv_fusion_tests.rs"]
mod full_attention_qkv_fusion_tests;
