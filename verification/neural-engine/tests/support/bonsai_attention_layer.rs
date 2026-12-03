//! One Ternary-Bonsai-2-2B full-attention decoder layer's weights as the
//! Neural Engine program takes them (issue #2900), beside the same weights
//! dense for the fp32 reference. The ternary projections are encoded as
//! `bonsai_layer_weights` describes.

use astronomical_neural_engine_research::attention_layer_reference::{
    AttentionLayerReferenceShape, AttentionLayerReferenceWeights,
};
use neural_engine::documents::decoder_layer::attention_layer::AttentionLayerWeights;
use neural_engine::documents::decoder_layer::attention_mixer::AttentionMixerWeights;
use neural_engine::documents::decoder_layer::layer_shape::AttentionMixerShape;
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;

use super::bonsai_layer_weights::{
    BonsaiMlp, HIDDEN_CHANNELS, INTERMEDIATE_CHANNELS, RMS_NORM_EPSILON, ROTATION_BLOCK_SIZE,
    dense_rows, lookup_table_parts,
};
use super::ternary_checkpoint::TernaryCheckpoint;

const QUERY_HEAD_COUNT: usize = 8;
const KEY_VALUE_HEAD_COUNT: usize = 2;
pub(crate) const ATTENTION_HEAD_DIMENSION: usize = 256;
/// A quarter of a head turns with position (`partial_rotary_factor`).
const ROTARY_DIMENSION: usize = 64;
pub(crate) const ROTARY_BASE: f32 = 10_000_000.0;

/// Bonsai 2B's attention sizes for a program with `context_token_count` slots.
pub(crate) fn bonsai_attention_shape(context_token_count: usize) -> AttentionMixerShape {
    AttentionMixerShape {
        query_head_count: QUERY_HEAD_COUNT,
        key_value_head_count: KEY_VALUE_HEAD_COUNT,
        head_dimension: ATTENTION_HEAD_DIMENSION,
        rotary_dimension: ROTARY_DIMENSION,
        context_token_count,
    }
}

/// Bonsai 2B's attention layer sizes for the fp32 reference over `token_count` tokens.
pub(crate) fn bonsai_attention_reference_shape(token_count: usize) -> AttentionLayerReferenceShape {
    AttentionLayerReferenceShape {
        hidden_channels: HIDDEN_CHANNELS,
        intermediate_channels: INTERMEDIATE_CHANNELS,
        query_head_count: QUERY_HEAD_COUNT,
        key_value_head_count: KEY_VALUE_HEAD_COUNT,
        head_dimension: ATTENTION_HEAD_DIMENSION,
        rotary_dimension: ROTARY_DIMENSION,
        rotary_base: ROTARY_BASE,
        rotation_block_size: ROTATION_BLOCK_SIZE,
        rms_norm_epsilon: RMS_NORM_EPSILON,
        token_count,
    }
}

/// Every weight of one full-attention layer, owned, in the program's form.
pub(crate) struct BonsaiAttentionLayer {
    input_norm_gain: Vec<f32>,
    query_key_value: Vec<SharedLookupTables>,
    query_norm_gain: Vec<f32>,
    key_norm_gain: Vec<f32>,
    output_projection: Vec<SharedLookupTables>,
    hidden_signs: Vec<f32>,
    attended_signs: Vec<f32>,
    mlp: BonsaiMlp,
    /// The same projections dense in f32, for the fp32 reference.
    dense_query_key_value: Vec<f32>,
    dense_output_projection: Vec<f32>,
    /// Weights a lookup table could not hold exactly; zero on Bonsai 2B.
    pub(crate) merged_weight_count: usize,
}

impl BonsaiAttentionLayer {
    pub(crate) fn read(checkpoint: &mut TernaryCheckpoint, layer_index: usize) -> Self {
        // The query projection's rows already hold each head's queries then its gate.
        let queries_and_gates = checkpoint.projection(layer_index, "self_attn.q_proj");
        let keys = checkpoint.projection(layer_index, "self_attn.k_proj");
        let values = checkpoint.projection(layer_index, "self_attn.v_proj");
        let output_projection = checkpoint.projection(layer_index, "self_attn.o_proj");
        let mlp = BonsaiMlp::read(checkpoint, layer_index);
        // One rotation serves the three projections reading the normalized
        // stream, which holds only because the checkpoint gives them the same signs.
        assert_eq!(queries_and_gates.signs, keys.signs);
        assert_eq!(queries_and_gates.signs, values.signs);
        let stacked = [&queries_and_gates, &keys, &values];
        let (query_key_value, query_key_value_merges) = lookup_table_parts(&stacked);
        let (output_parts, output_merges) = lookup_table_parts(&[&output_projection]);
        Self {
            input_norm_gain: checkpoint.layer_values(layer_index, "input_layernorm.weight"),
            query_norm_gain: checkpoint.layer_values(layer_index, "self_attn.q_norm.weight"),
            key_norm_gain: checkpoint.layer_values(layer_index, "self_attn.k_norm.weight"),
            dense_query_key_value: dense_rows(&stacked),
            dense_output_projection: dense_rows(&[&output_projection]),
            query_key_value,
            output_projection: output_parts,
            hidden_signs: queries_and_gates.signs,
            attended_signs: output_projection.signs,
            merged_weight_count: query_key_value_merges + output_merges + mlp.merged_weight_count,
            mlp,
        }
    }

    pub(crate) fn weights(&self) -> AttentionLayerWeights<'_> {
        AttentionLayerWeights {
            input_norm_gain: &self.input_norm_gain,
            mixer: AttentionMixerWeights {
                query_key_value: &self.query_key_value,
                query_norm_gain: &self.query_norm_gain,
                key_norm_gain: &self.key_norm_gain,
                output_projection: &self.output_projection,
                hidden_signs: &self.hidden_signs,
                attended_signs: &self.attended_signs,
            },
            mlp: self.mlp.weights(),
        }
    }

    /// The same weights for the fp32 reference, projections dense.
    pub(crate) fn reference_weights(&self) -> AttentionLayerReferenceWeights<'_> {
        AttentionLayerReferenceWeights {
            input_norm_gain: &self.input_norm_gain,
            query_key_value: &self.dense_query_key_value,
            query_norm_gain: &self.query_norm_gain,
            key_norm_gain: &self.key_norm_gain,
            output_projection: &self.dense_output_projection,
            hidden_signs: &self.hidden_signs,
            attended_signs: &self.attended_signs,
            mlp: self.mlp.reference_weights(),
        }
    }
}
