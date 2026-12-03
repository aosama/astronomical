//! One Bonsai 2B layer's shapes filled with synthetic ternary weights, so a
//! stitching measurement can build programs without opening the checkpoint.
//! The values are not the model's. The shapes, the lookup-table packing and
//! the operation graph are.

use neural_engine::documents::decoder_layer::decoder_mlp::DecoderMlpWeights;
use neural_engine::documents::decoder_layer::deltanet_layer::DeltaNetLayerWeights;
use neural_engine::documents::decoder_layer::deltanet_mixer::DeltaNetMixerWeights;
use neural_engine::weights::half_precision::f32_slice_to_f16_bits;
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;

use super::bonsai_layer_weights::{DELTANET_MIXER_SHAPE, HIDDEN_CHANNELS, INTERMEDIATE_CHANNELS};

const PART_INPUTS: usize = 2048;
const ROWS_PER_TABLE: usize = 8;

/// Weights one stacked program borrows. Built once and reused for every layer.
pub(crate) struct SyntheticBonsaiLayer {
    hidden_signs: Vec<f32>,
    intermediate_signs: Vec<f32>,
    value_signs: Vec<f32>,
    norm_gain: Vec<f32>,
    head_norm_gain: Vec<f32>,
    gate_weights: Vec<f32>,
    head_scalars: Vec<f32>,
    convolution_weight: Vec<f32>,
    query_key_value_and_gate: Vec<SharedLookupTables>,
    output_projection: Vec<SharedLookupTables>,
    gate_and_up: Vec<SharedLookupTables>,
    down: Vec<SharedLookupTables>,
}

impl SyntheticBonsaiLayer {
    pub(crate) fn build() -> Self {
        let heads = DELTANET_MIXER_SHAPE.heads;
        let convolution_channels = DELTANET_MIXER_SHAPE.convolution_channels();
        eprintln!("[stacked-reply] encoding synthetic ternary weights");
        Self {
            hidden_signs: unit_signs(HIDDEN_CHANNELS),
            intermediate_signs: unit_signs(INTERMEDIATE_CHANNELS),
            value_signs: unit_signs(heads.value_channels()),
            norm_gain: vec![1.0; HIDDEN_CHANNELS],
            head_norm_gain: vec![1.0; heads.value_dimension],
            gate_weights: vec![0.05; heads.head_count * HIDDEN_CHANNELS],
            head_scalars: vec![0.1; heads.head_count],
            convolution_weight: vec![
                0.25;
                convolution_channels
                    * DELTANET_MIXER_SHAPE.convolution_kernel_width
            ],
            query_key_value_and_gate: contraction_parts(
                convolution_channels + heads.value_channels(),
                HIDDEN_CHANNELS,
            ),
            output_projection: contraction_parts(HIDDEN_CHANNELS, heads.value_channels()),
            gate_and_up: contraction_parts(2 * INTERMEDIATE_CHANNELS, HIDDEN_CHANNELS),
            down: contraction_parts(HIDDEN_CHANNELS, INTERMEDIATE_CHANNELS),
        }
    }

    pub(crate) fn deltanet_weights(&self) -> DeltaNetLayerWeights<'_> {
        DeltaNetLayerWeights {
            input_norm_gain: &self.norm_gain,
            mixer: DeltaNetMixerWeights {
                query_key_value_and_gate: &self.query_key_value_and_gate,
                update_logit_weight: &self.gate_weights,
                decay_input_weight: &self.gate_weights,
                decay_rate_logarithm: &self.head_scalars,
                decay_interval_bias: &self.head_scalars,
                value_signs: &self.value_signs,
                convolution_weight: &self.convolution_weight,
                output_projection: &self.output_projection,
                head_norm_gain: &self.head_norm_gain,
                hidden_signs: &self.hidden_signs,
            },
            mlp: self.mlp_weights(),
        }
    }

    pub(crate) fn query_key_value_and_gate_tables(&self) -> &[SharedLookupTables] {
        &self.query_key_value_and_gate
    }

    pub(crate) fn output_projection_tables(&self) -> &[SharedLookupTables] {
        &self.output_projection
    }

    pub(crate) fn gate_and_up_tables(&self) -> &[SharedLookupTables] {
        &self.gate_and_up
    }

    pub(crate) fn down_projection_tables(&self) -> &[SharedLookupTables] {
        &self.down
    }

    fn mlp_weights(&self) -> DecoderMlpWeights<'_> {
        DecoderMlpWeights {
            gate_and_up: &self.gate_and_up,
            hidden_signs: &self.hidden_signs,
            down: &self.down,
            post_mixer_norm_gain: &self.norm_gain,
            intermediate_signs: &self.intermediate_signs,
        }
    }
}

pub(crate) fn unit_signs(channel_count: usize) -> Vec<f32> {
    let mut signs = Vec::with_capacity(channel_count);
    for channel_index in 0..channel_count {
        signs.push(if channel_index.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        });
    }
    signs
}

fn contraction_parts(output_channels: usize, input_channels: usize) -> Vec<SharedLookupTables> {
    let mut parts = Vec::new();
    let mut covered_inputs = 0;
    while covered_inputs < input_channels {
        let part_inputs = (input_channels - covered_inputs).min(PART_INPUTS);
        parts.push(ternary_tables(output_channels, part_inputs));
        covered_inputs += part_inputs;
    }
    parts
}

fn ternary_tables(output_channels: usize, input_channels: usize) -> SharedLookupTables {
    let weight_count = output_channels * input_channels;
    let mut weights = Vec::with_capacity(weight_count);
    for weight_index in 0..weight_count {
        weights.push(0.5 * ((weight_index % 3) as f32 - 1.0));
    }
    SharedLookupTables::from_fp16_weights(
        &f32_slice_to_f16_bits(&weights),
        output_channels,
        input_channels,
        ROWS_PER_TABLE,
    )
    .expect("synthetic ternary weights encode")
}
