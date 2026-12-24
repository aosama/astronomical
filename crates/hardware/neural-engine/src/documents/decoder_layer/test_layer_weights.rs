//! A tiny DeltaNet layer for the builders' tests: hidden 8, one head of 4,
//! a kernel of 2, rotation blocks of 4, an MLP of 8. The tiny full-attention
//! layer beside it has two query heads of 4 over one key-value head. Every ternary projection
//! holds `{−0.5, 0, 0.5}`, which a shared table holds exactly.

use super::attention_layer::AttentionLayerWeights;
use super::attention_mixer::AttentionMixerWeights;
use super::decoder_mlp::DecoderMlpWeights;
use super::deltanet_layer::DeltaNetLayerWeights;
use super::deltanet_mixer::DeltaNetMixerWeights;
use super::layer_shape::{AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape};
use crate::documents::gated_delta_layout::GatedDeltaHeads;
use crate::weights::half_precision::f32_slice_to_f16_bits;
use crate::weights::shared_lookup_tables::SharedLookupTables;

pub(crate) const HIDDEN: usize = 8;
pub(crate) const INTERMEDIATE: usize = 8;

pub(crate) const TINY_MIXER_SHAPE: DeltaNetMixerShape = DeltaNetMixerShape {
    heads: GatedDeltaHeads {
        head_count: 1,
        key_dimension: 4,
        value_dimension: 4,
    },
    key_head_count: 1,
    convolution_kernel_width: 2,
    recurrence_chunk_token_count: 2,
};

pub(crate) fn tiny_layer_shape(token_count: usize) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_channels: HIDDEN,
        intermediate_channels: INTERMEDIATE,
        rotation_block_size: 4,
        rms_norm_epsilon: 1.0e-6,
        token_count,
    }
}

/// `[output][input]` ternary weights as one contraction part.
pub(crate) fn ternary_tables(output_channels: usize, input_channels: usize) -> SharedLookupTables {
    let mut ternary_values = Vec::with_capacity(output_channels * input_channels);
    for weight_index in 0..output_channels * input_channels {
        ternary_values.push(0.5 * ((weight_index % 3) as f32 - 1.0));
    }
    SharedLookupTables::from_fp16_weights(
        &f32_slice_to_f16_bits(&ternary_values),
        output_channels,
        input_channels,
        1,
    )
    .expect("tiny ternary weights encode")
}

/// Owns everything a tiny layer's weights borrow.
pub(crate) struct TinyLayer {
    pub(crate) unit_gains: Vec<f32>,
    pub(crate) signs: Vec<f32>,
    pub(crate) head_values: Vec<f32>,
    pub(crate) gate_weights: Vec<f32>,
    pub(crate) convolution_weight: Vec<f32>,
    pub(crate) mixer_inputs: Vec<SharedLookupTables>,
    pub(crate) output_projection: Vec<SharedLookupTables>,
    pub(crate) gate_and_up: Vec<SharedLookupTables>,
    pub(crate) down: Vec<SharedLookupTables>,
}

impl TinyLayer {
    pub(crate) fn new() -> Self {
        let heads = TINY_MIXER_SHAPE.heads;
        let convolution_channels = TINY_MIXER_SHAPE.convolution_channels();
        Self {
            unit_gains: vec![1.0; HIDDEN],
            signs: vec![1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
            head_values: vec![0.25; heads.head_count],
            gate_weights: vec![0.125; heads.head_count * HIDDEN],
            convolution_weight: vec![0.5; convolution_channels * 2],
            mixer_inputs: vec![ternary_tables(
                convolution_channels + heads.value_channels(),
                HIDDEN,
            )],
            output_projection: vec![ternary_tables(HIDDEN, heads.value_channels())],
            gate_and_up: vec![ternary_tables(2 * INTERMEDIATE, HIDDEN)],
            down: vec![ternary_tables(HIDDEN, INTERMEDIATE)],
        }
    }

    pub(crate) fn weights(&self) -> DeltaNetLayerWeights<'_> {
        let value_dimension = TINY_MIXER_SHAPE.heads.value_dimension;
        DeltaNetLayerWeights {
            input_norm_gain: &self.unit_gains,
            mixer: DeltaNetMixerWeights {
                query_key_value_and_gate: &self.mixer_inputs,
                update_logit_weight: &self.gate_weights,
                decay_input_weight: &self.gate_weights,
                decay_rate_logarithm: &self.head_values,
                decay_interval_bias: &self.head_values,
                convolution_weight: &self.convolution_weight,
                head_norm_gain: &self.unit_gains[..value_dimension],
                output_projection: &self.output_projection,
                hidden_signs: &self.signs,
                value_signs: &self.signs[..value_dimension],
            },
            mlp: DecoderMlpWeights {
                post_mixer_norm_gain: &self.unit_gains,
                gate_and_up: &self.gate_and_up,
                down: &self.down,
                hidden_signs: &self.signs,
                intermediate_signs: &self.signs,
            },
        }
    }
}

/// Two query heads of 4 over one key-value head, the first 2 dimensions of a
/// head turning with position, and `context_token_count` context slots.
pub(crate) fn tiny_attention_shape(context_token_count: usize) -> AttentionMixerShape {
    AttentionMixerShape {
        query_head_count: 2,
        key_value_head_count: 1,
        head_dimension: 4,
        rotary_dimension: 2,
        context_token_count,
    }
}

/// Owns everything a tiny full-attention layer's weights borrow.
pub(crate) struct TinyAttentionLayer {
    pub(crate) unit_gains: Vec<f32>,
    pub(crate) signs: Vec<f32>,
    pub(crate) query_key_value: Vec<SharedLookupTables>,
    pub(crate) output_projection: Vec<SharedLookupTables>,
    pub(crate) gate_and_up: Vec<SharedLookupTables>,
    pub(crate) down: Vec<SharedLookupTables>,
}

impl TinyAttentionLayer {
    pub(crate) fn new() -> Self {
        let mixer_shape = tiny_attention_shape(0);
        Self {
            unit_gains: vec![1.0; HIDDEN],
            signs: vec![1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
            query_key_value: vec![ternary_tables(mixer_shape.projected_channels(), HIDDEN)],
            output_projection: vec![ternary_tables(HIDDEN, mixer_shape.query_channels())],
            gate_and_up: vec![ternary_tables(2 * INTERMEDIATE, HIDDEN)],
            down: vec![ternary_tables(HIDDEN, INTERMEDIATE)],
        }
    }

    pub(crate) fn weights(&self) -> AttentionLayerWeights<'_> {
        let head_dimension = tiny_attention_shape(0).head_dimension;
        AttentionLayerWeights {
            input_norm_gain: &self.unit_gains,
            mixer: AttentionMixerWeights {
                query_key_value: &self.query_key_value,
                query_norm_gain: &self.unit_gains[..head_dimension],
                key_norm_gain: &self.unit_gains[..head_dimension],
                output_projection: &self.output_projection,
                hidden_signs: &self.signs,
                attended_signs: &self.signs,
            },
            mlp: DecoderMlpWeights {
                post_mixer_norm_gain: &self.unit_gains,
                gate_and_up: &self.gate_and_up,
                down: &self.down,
                hidden_signs: &self.signs,
                intermediate_signs: &self.signs,
            },
        }
    }
}
