//! Decoder-layer and whole-model weight containers owned by `prism-ternary`.

use std::rc::Rc;

use mlx_bridge::MlxArray;
use runtime_integration::MlxSafetensors;

use super::fusion::{FusedDenseMlpGateUp, FusedFullAttentionQkv, FusedLinearAttentionInputs};
use super::projection::{PrismAffineWeights, PrismProjection};
use crate::rotation::HadamardRotation;

/// One Gated DeltaNet linear-attention block's weights.
///
/// Folded ternary packs store `in_proj_qkv` and `in_proj_z` as 2-bit
/// group-128 Hadamard-rotated weights and `in_proj_b` / `in_proj_a` as
/// unrotated FP16 weights, so sibling fusion produces split
/// `[qkv; z]` + `[b; a]` combined projections.
#[derive(Debug)]
pub struct PrismLinearAttentionWeights {
    pub qkv_projection: PrismProjection,
    pub output_gate_projection: PrismProjection,
    pub update_rate_projection: PrismProjection,
    pub decay_interval_projection: PrismProjection,
    pub output_projection: PrismProjection,
    pub fused_input_projections: Option<FusedLinearAttentionInputs>,
    pub convolution_weight: MlxArray,
    pub decay_interval_bias: MlxArray,
    pub decay_rate_logarithm: MlxArray,
    pub normalization_weight: MlxArray,
}

/// One GQA full-attention block's weights (interleaved `[q; k; v]` or
/// de-interleaved `[q_queries; k; v; q_gate]` when 64-aligned).
#[derive(Debug)]
pub struct PrismFullAttentionWeights {
    pub query_projection: PrismProjection,
    pub key_projection: PrismProjection,
    pub value_projection: PrismProjection,
    pub output_projection: PrismProjection,
    pub fused_qkv_projection: Option<FusedFullAttentionQkv>,
    pub query_normalization_weight: MlxArray,
    pub key_normalization_weight: MlxArray,
}

/// Attention variant of one decoder layer.
#[derive(Debug)]
pub enum PrismAttentionWeights {
    Linear(PrismLinearAttentionWeights),
    Full(PrismFullAttentionWeights),
}

/// One dense SwiGLU MLP block's weights (with optional fused `[gate; up]`).
#[derive(Debug)]
pub struct PrismDenseMlpWeights {
    pub gate_projection: PrismProjection,
    pub up_projection: PrismProjection,
    pub down_projection: PrismProjection,
    pub fused_gate_up_projection: Option<FusedDenseMlpGateUp>,
}

/// Complete weights for one Prism decoder layer.
#[derive(Debug)]
pub struct PrismDecoderLayerWeights {
    pub input_normalization_weight: MlxArray,
    pub post_attention_normalization_weight: MlxArray,
    pub attention_weights: PrismAttentionWeights,
    pub mlp_weights: PrismDenseMlpWeights,
}

impl PrismDecoderLayerWeights {
    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.input_normalization_weight);
        arrays.push(&self.post_attention_normalization_weight);
        match &self.attention_weights {
            PrismAttentionWeights::Linear(linear) => {
                linear.qkv_projection.append_array_references(arrays);
                linear
                    .output_gate_projection
                    .append_array_references(arrays);
                linear
                    .update_rate_projection
                    .append_array_references(arrays);
                linear
                    .decay_interval_projection
                    .append_array_references(arrays);
                linear.output_projection.append_array_references(arrays);
                if let Some(fused) = &linear.fused_input_projections {
                    fused.combined.append_array_references(arrays);
                    if let Some(rates) = &fused.combined_rates {
                        rates.append_array_references(arrays);
                    }
                }
                arrays.push(&linear.convolution_weight);
                arrays.push(&linear.decay_interval_bias);
                arrays.push(&linear.decay_rate_logarithm);
                arrays.push(&linear.normalization_weight);
            }
            PrismAttentionWeights::Full(full) => {
                full.query_projection.append_array_references(arrays);
                full.key_projection.append_array_references(arrays);
                full.value_projection.append_array_references(arrays);
                full.output_projection.append_array_references(arrays);
                if let Some(fused) = &full.fused_qkv_projection {
                    fused.combined.append_array_references(arrays);
                }
                arrays.push(&full.query_normalization_weight);
                arrays.push(&full.key_normalization_weight);
            }
        }
        self.mlp_weights
            .gate_projection
            .append_array_references(arrays);
        self.mlp_weights
            .up_projection
            .append_array_references(arrays);
        self.mlp_weights
            .down_projection
            .append_array_references(arrays);
        if let Some(fused) = &self.mlp_weights.fused_gate_up_projection {
            fused.combined.append_array_references(arrays);
        }
    }
}

/// Whole bound Prism ternary model weights.
#[derive(Debug)]
pub struct PrismModelWeights {
    pub embedding_weights: PrismAffineWeights,
    pub embedding_rotation: Option<Rc<HadamardRotation>>,
    pub final_normalization_weight: MlxArray,
    pub output_head: PrismProjection,
    pub has_tied_embeddings: bool,
    pub decoder_layer_weights: Vec<PrismDecoderLayerWeights>,
    pub shard_map: Option<MlxSafetensors>,
}

impl PrismModelWeights {
    /// Drops the backing safetensors map once all tensors are materialized or
    /// converted to register order so original bytes are not kept alive twice.
    pub fn release_shard_map(&mut self) {
        self.shard_map = None;
    }
}

fn collect_linear_projections(
    linear: &mut PrismLinearAttentionWeights,
) -> Vec<&mut PrismProjection> {
    let mut projections = Vec::with_capacity(7);
    projections.push(&mut linear.qkv_projection);
    projections.push(&mut linear.output_gate_projection);
    projections.push(&mut linear.update_rate_projection);
    projections.push(&mut linear.decay_interval_projection);
    projections.push(&mut linear.output_projection);
    if let Some(fused) = &mut linear.fused_input_projections {
        projections.push(&mut fused.combined);
        projections.extend(fused.combined_rates.as_mut());
    }
    projections
}

fn collect_full_projections(full: &mut PrismFullAttentionWeights) -> Vec<&mut PrismProjection> {
    let mut projections = Vec::with_capacity(5);
    projections.push(&mut full.query_projection);
    projections.push(&mut full.key_projection);
    projections.push(&mut full.value_projection);
    projections.push(&mut full.output_projection);
    if let Some(fused) = &mut full.fused_qkv_projection {
        projections.push(&mut fused.combined);
    }
    projections
}

/// Returns mutable references to every projection owned by one decoder layer.
pub fn layer_projections(layer: &mut PrismDecoderLayerWeights) -> Vec<&mut PrismProjection> {
    let mut projections = match &mut layer.attention_weights {
        PrismAttentionWeights::Linear(linear) => collect_linear_projections(linear),
        PrismAttentionWeights::Full(full) => collect_full_projections(full),
    };
    projections.extend([
        &mut layer.mlp_weights.gate_projection,
        &mut layer.mlp_weights.up_projection,
        &mut layer.mlp_weights.down_projection,
    ]);
    projections.extend(
        layer
            .mlp_weights
            .fused_gate_up_projection
            .as_mut()
            .map(|fused| &mut fused.combined),
    );
    projections
}
