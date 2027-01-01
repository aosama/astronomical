//! Load-time sibling row concatenation for Prism folded ternary packs using
//! `model_primitives::affine_concatenation`: split linear `[qkv; z]` + `[b; a]`,
//! interleaved `[q; k; v]` (or de-interleaved `[q_queries; k; v; q_gate]`), and
//! dense `[gate; up]`.

use std::rc::Rc;

pub use model_primitives::affine_concatenation::{
    FusedFullAttentionQkvLayout, FusedLinearAttentionLayout, FusedProjectionCounts,
};
use model_primitives::affine_concatenation::{
    concatenate_affine_weight_views, deinterleave_rows_by_head_halves,
    deinterleaved_query_head_count,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::layer_weights::{
    PrismAttentionWeights, PrismDecoderLayerWeights, PrismDenseMlpWeights,
    PrismFullAttentionWeights, PrismLinearAttentionWeights,
};
use super::projection::{
    HadamardRotatedWeights, PrismAffineWeights, PrismProjection, PrismProjectionStorage,
};
use crate::rotation::HadamardRotation;

/// Split `[in_proj_qkv; in_proj_z]` + `[in_proj_b; in_proj_a]` (or all-4 when
/// sharing quantization and rotation).
#[derive(Debug)]
pub struct FusedLinearAttentionInputs {
    pub combined: PrismProjection,
    pub combined_rates: Option<PrismProjection>,
    pub layout: FusedLinearAttentionLayout,
}

/// Concatenated full-attention projection: `[q_queries; k; v; q_gate]` when
/// de-interleaved or `[q; k; v]` otherwise.
#[derive(Debug)]
pub struct FusedFullAttentionQkv {
    pub combined: PrismProjection,
    pub layout: FusedFullAttentionQkvLayout,
}

/// Concatenated `[gate_proj; up_proj]` projection for one dense MLP.
#[derive(Debug)]
pub struct FusedDenseMlpGateUp {
    pub combined: PrismProjection,
    pub gate_width: i32,
    pub up_width: i32,
}

/// Fuses one decoder layer's shared-input projections in place.
pub fn fuse_decoder_layer_shared_projections(
    runtime: &MlxRuntime,
    layer: &mut PrismDecoderLayerWeights,
) -> Result<FusedProjectionCounts, MlxRuntimeError> {
    let mut counts = FusedProjectionCounts::default();
    match &mut layer.attention_weights {
        PrismAttentionWeights::Linear(linear) => {
            if let Some(padding) = fuse_linear_inputs(runtime, linear)? {
                counts.linear_attention_layers += 1;
                counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(padding);
            }
        }
        PrismAttentionWeights::Full(full) => {
            if let Some(padding) = fuse_full_qkv(runtime, full)? {
                counts.full_attention_layers += 1;
                counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(padding);
            }
        }
    }
    if let Some(padding) = fuse_mlp_gate_up(runtime, &mut layer.mlp_weights)? {
        counts.dense_mlp_layers += 1;
        counts.added_padding_bytes = counts.added_padding_bytes.saturating_add(padding);
    }
    Ok(counts)
}

fn fuse_linear_inputs(
    runtime: &MlxRuntime,
    linear: &mut PrismLinearAttentionWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let Some((combined, qkv_widths, qkv_padding)) = fuse_projection_pair(
        runtime,
        &linear.qkv_projection,
        &linear.output_gate_projection,
        "z",
    )?
    else {
        return Ok(None);
    };
    let Some((combined_rates, rate_widths, rate_padding)) = fuse_projection_pair(
        runtime,
        &linear.update_rate_projection,
        &linear.decay_interval_projection,
        "a",
    )?
    else {
        return Ok(None);
    };
    linear.qkv_projection.storage = PrismProjectionStorage::FusedIntoParent;
    linear.output_gate_projection.storage = PrismProjectionStorage::FusedIntoParent;
    linear.update_rate_projection.storage = PrismProjectionStorage::FusedIntoParent;
    linear.decay_interval_projection.storage = PrismProjectionStorage::FusedIntoParent;
    linear.fused_input_projections = Some(FusedLinearAttentionInputs {
        combined,
        combined_rates: Some(combined_rates),
        layout: FusedLinearAttentionLayout {
            is_all_four_combined: false,
            qkv_width: qkv_widths[0],
            output_gate_width: qkv_widths[1],
            update_rate_width: rate_widths[0],
            decay_interval_width: rate_widths[1],
        },
    });
    Ok(Some(qkv_padding.saturating_add(rate_padding)))
}

fn fuse_full_qkv(
    runtime: &MlxRuntime,
    full: &mut PrismFullAttentionWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let head_dim = full
        .query_normalization_weight
        .shape()
        .first()
        .copied()
        .unwrap_or(0);
    if let Some((q_only, q_gate)) =
        try_deinterleave_query_gate(runtime, &full.query_projection, head_dim)?
        && let Some(padding) = try_fuse_full_list(runtime, full, &q_only, Some(&q_gate))?
    {
        return Ok(Some(padding));
    }
    let fused_name = format!("{}+k+v", full.query_projection.module_name);
    let Some((combined, widths, padding)) = concat_matching(
        runtime,
        &fused_name,
        &[
            &full.query_projection,
            &full.key_projection,
            &full.value_projection,
        ],
    )?
    else {
        return Ok(None);
    };
    mark_full_fused(full);
    full.fused_qkv_projection = Some(FusedFullAttentionQkv {
        combined,
        layout: FusedFullAttentionQkvLayout {
            query_width: widths[0],
            key_width: widths[1],
            value_width: widths[2],
            indexer_qk_width: 0,
            output_gate_width: 0,
        },
    });
    Ok(Some(padding))
}

fn try_fuse_full_list(
    runtime: &MlxRuntime,
    full: &mut PrismFullAttentionWeights,
    q_only: &PrismProjection,
    q_gate: Option<&PrismProjection>,
) -> Result<Option<u64>, MlxRuntimeError> {
    let mut parts = vec![q_only, &full.key_projection, &full.value_projection];
    if let Some(gate) = q_gate {
        parts.push(gate);
    }
    let fused_name = format!("{}+k+v+gate", full.query_projection.module_name);
    let Some((combined, widths, padding)) = concat_matching(runtime, &fused_name, &parts)? else {
        return Ok(None);
    };
    mark_full_fused(full);
    full.fused_qkv_projection = Some(FusedFullAttentionQkv {
        combined,
        layout: FusedFullAttentionQkvLayout {
            query_width: widths[0],
            key_width: widths[1],
            value_width: widths[2],
            indexer_qk_width: 0,
            output_gate_width: widths.get(3).copied().unwrap_or(0),
        },
    });
    Ok(Some(padding))
}

fn mark_full_fused(full: &mut PrismFullAttentionWeights) {
    full.query_projection.storage = PrismProjectionStorage::FusedIntoParent;
    full.key_projection.storage = PrismProjectionStorage::FusedIntoParent;
    full.value_projection.storage = PrismProjectionStorage::FusedIntoParent;
}

fn fuse_mlp_gate_up(
    runtime: &MlxRuntime,
    mlp: &mut PrismDenseMlpWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let Some((combined, widths, padding)) =
        fuse_projection_pair(runtime, &mlp.gate_projection, &mlp.up_projection, "up")?
    else {
        return Ok(None);
    };
    mlp.gate_projection.storage = PrismProjectionStorage::FusedIntoParent;
    mlp.up_projection.storage = PrismProjectionStorage::FusedIntoParent;
    mlp.fused_gate_up_projection = Some(FusedDenseMlpGateUp {
        combined,
        gate_width: widths[0],
        up_width: widths[1],
    });
    Ok(Some(padding))
}

fn fuse_projection_pair(
    runtime: &MlxRuntime,
    first: &PrismProjection,
    second: &PrismProjection,
    second_suffix: &str,
) -> Result<Option<(PrismProjection, Vec<i32>, u64)>, MlxRuntimeError> {
    let fused_name = format!("{}+{second_suffix}", first.module_name);
    concat_matching(runtime, &fused_name, &[first, second])
}

fn concat_matching(
    runtime: &MlxRuntime,
    fused_name: &str,
    projections: &[&PrismProjection],
) -> Result<Option<(PrismProjection, Vec<i32>, u64)>, MlxRuntimeError> {
    let Some((weights, shared_rotation)) = extract_matching_weights(projections) else {
        return Ok(None);
    };
    let views: Vec<_> = weights.iter().map(|weight| weight.as_view()).collect();
    let Some((fused_weights, widths, padding)) = concatenate_affine_weight_views(runtime, &views)?
    else {
        return Ok(None);
    };
    let wrapped = wrap_rotation(
        PrismProjection::named(fused_name, fused_weights),
        shared_rotation,
    );
    Ok(Some((wrapped, widths, padding)))
}

fn extract_matching_weights<'w>(
    projections: &[&'w PrismProjection],
) -> Option<(Vec<&'w PrismAffineWeights>, Option<Rc<HadamardRotation>>)> {
    if projections.len() < 2 {
        return None;
    }
    let mut list = Vec::with_capacity(projections.len());
    match &projections[0].storage {
        PrismProjectionStorage::Bound(first) => {
            list.push(first);
            for proj in &projections[1..] {
                list.push(proj.bound()?);
            }
            Some((list, None))
        }
        PrismProjectionStorage::HadamardRotated(first_rot) => {
            list.push(&first_rot.weights);
            for proj in &projections[1..] {
                let PrismProjectionStorage::HadamardRotated(rot) = &proj.storage else {
                    return None;
                };
                if !Rc::ptr_eq(&rot.rotation, &first_rot.rotation) {
                    return None;
                }
                list.push(&rot.weights);
            }
            Some((list, Some(Rc::clone(&first_rot.rotation))))
        }
        _ => None,
    }
}

fn try_deinterleave_query_gate(
    runtime: &MlxRuntime,
    query_proj: &PrismProjection,
    head_dim: i32,
) -> Result<Option<(PrismProjection, PrismProjection)>, MlxRuntimeError> {
    let (weights, rotation) = match &query_proj.storage {
        PrismProjectionStorage::Bound(w) => (w, None),
        PrismProjectionStorage::HadamardRotated(r) => (&r.weights, Some(Rc::clone(&r.rotation))),
        _ => return Ok(None),
    };
    let PrismAffineWeights::Quantized {
        packed_weight,
        quantization_scales,
        quantization_biases,
        quantization_group_size,
        quantization_bits,
    } = weights
    else {
        return Ok(None);
    };
    let total_rows = packed_weight.shape().first().copied().unwrap_or(0);
    let Some(heads) = deinterleaved_query_head_count(total_rows, head_dim) else {
        return Ok(None);
    };
    let (qw, gw) = deinterleave_rows_by_head_halves(runtime, packed_weight, heads, head_dim)?;
    let (qs, gs) = deinterleave_rows_by_head_halves(runtime, quantization_scales, heads, head_dim)?;
    let (qb, gb) = deinterleave_rows_by_head_halves(runtime, quantization_biases, heads, head_dim)?;
    let q_proj = wrap_rotation(
        PrismProjection::named(
            &format!("{}.queries", query_proj.module_name),
            PrismAffineWeights::Quantized {
                packed_weight: qw,
                quantization_scales: qs,
                quantization_biases: qb,
                quantization_group_size: *quantization_group_size,
                quantization_bits: *quantization_bits,
            },
        ),
        rotation.clone(),
    );
    let g_proj = wrap_rotation(
        PrismProjection::named(
            &format!("{}.gate", query_proj.module_name),
            PrismAffineWeights::Quantized {
                packed_weight: gw,
                quantization_scales: gs,
                quantization_biases: gb,
                quantization_group_size: *quantization_group_size,
                quantization_bits: *quantization_bits,
            },
        ),
        rotation,
    );
    Ok(Some((q_proj, g_proj)))
}

fn wrap_rotation(
    mut proj: PrismProjection,
    rotation: Option<Rc<HadamardRotation>>,
) -> PrismProjection {
    let Some(rotation) = rotation else {
        return proj;
    };
    proj.storage = match proj.storage {
        PrismProjectionStorage::Bound(weights) => {
            PrismProjectionStorage::HadamardRotated(HadamardRotatedWeights { weights, rotation })
        }
        other => other,
    };
    proj
}
