//! Every value between two primitives of one Bonsai 2B full-attention layer,
//! exact in fp32 over real hidden states (issue #2900, rung 3b): what each
//! primitive is handed when it is measured alone.

use astronomical_neural_engine_research::attention_layer_reference::{
    AttentionLayerReferenceError, AttentionLayerReferenceShape, AttentionLayerReferenceWeights,
    AttentionProjections, causal_attention, gated_attention, rotary_applied, split_projections,
};
use astronomical_neural_engine_research::deltanet_layer_reference::{
    channel_rms_norm, hadamard_rotated, per_head_rms_norm, project,
};

/// The mixer's values in the order the layer computes them, channel-major.
pub(crate) struct BonsaiAttentionValues {
    pub(crate) rotated: Vec<f32>,
    /// Queries, gate, keys and values as projected, before any norm.
    pub(crate) projections: AttentionProjections,
    pub(crate) normalized_queries: Vec<f32>,
    /// Normalized and turned to positions `0..tokens`.
    pub(crate) positioned_queries: Vec<f32>,
    pub(crate) positioned_keys: Vec<f32>,
    pub(crate) attended: Vec<f32>,
    pub(crate) gated: Vec<f32>,
    pub(crate) rotated_gated: Vec<f32>,
}

impl BonsaiAttentionValues {
    pub(crate) fn exact(
        shape: AttentionLayerReferenceShape,
        weights: &AttentionLayerReferenceWeights<'_>,
        hidden_states: &[f32],
    ) -> Result<Self, AttentionLayerReferenceError> {
        let query_heads = shape.helper_shape(shape.query_head_count);
        let key_heads = shape.helper_shape(shape.key_value_head_count);
        let block_size = shape.rotation_block_size;
        let normalized = channel_rms_norm(hidden_states, weights.input_norm_gain, query_heads);
        let rotated = hadamard_rotated(
            &normalized,
            weights.hidden_signs,
            block_size,
            shape.token_count,
        );
        let projected = project(
            weights.query_key_value,
            &rotated,
            2 * (shape.query_channels() + shape.key_value_channels()),
            query_heads,
        )
        .map_err(AttentionLayerReferenceError::Layer)?;
        let projections = split_projections(&projected, shape)?;
        let normalized_queries =
            per_head_rms_norm(&projections.queries, weights.query_norm_gain, query_heads);
        let normalized_keys =
            per_head_rms_norm(&projections.keys, weights.key_norm_gain, key_heads);
        let positioned_queries = rotary_applied(&normalized_queries, 0, shape);
        let positioned_keys = rotary_applied(&normalized_keys, 0, shape);
        let attended = causal_attention(
            &positioned_queries,
            &positioned_keys,
            &projections.values,
            shape,
        )?;
        let gated = gated_attention(&attended, &projections.output_gate);
        let rotated_gated = hadamard_rotated(
            &gated,
            weights.attended_signs,
            block_size,
            shape.token_count,
        );
        Ok(Self {
            rotated,
            projections,
            normalized_queries,
            positioned_queries,
            positioned_keys,
            attended,
            gated,
            rotated_gated,
        })
    }
}
