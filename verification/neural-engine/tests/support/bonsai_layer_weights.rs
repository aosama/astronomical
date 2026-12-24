//! One Ternary-Bonsai-2-2B decoder layer's weights as the Neural Engine
//! program takes them (issue #2900): the ternary projections re-encoded as
//! 8-bit codes into lookup tables that 8 rows share, the rest as stored.
//!
//! A Bonsai row holds zero and about two values per 128-input block (codes 0,
//! 1 and 2 of `scale · code − scale`), so 8 rows of a 2,048-input part hold at
//! most 255 distinct values, measured across layers 0 and 3: they fit one
//! 256-entry table with nothing rounded. Wider inputs (the MLP's down
//! projection reads 6,144) split into contraction parts of 2,048. The
//! encoder still merges the two closest values if a table overflows, and
//! `merged_weight_count` reports any weight that moved.

use astronomical_neural_engine_research::deltanet_layer_reference::{
    DeltaNetLayerReferenceShape, DeltaNetLayerReferenceWeights, MlpReferenceWeights,
};
use neural_engine::documents::decoder_layer::decoder_mlp::DecoderMlpWeights;
use neural_engine::documents::decoder_layer::deltanet_layer::DeltaNetLayerWeights;
use neural_engine::documents::decoder_layer::deltanet_mixer::DeltaNetMixerWeights;
use neural_engine::documents::decoder_layer::layer_shape::{DecoderLayerShape, DeltaNetMixerShape};
use neural_engine::documents::gated_delta_layout::GatedDeltaHeads;
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;

use super::ternary_checkpoint::{TernaryCheckpoint, TernaryProjection};

pub(crate) const HIDDEN_CHANNELS: usize = 2048;
pub(crate) const INTERMEDIATE_CHANNELS: usize = 6144;
pub(crate) const ROTATION_BLOCK_SIZE: usize = 512;
pub(crate) const RMS_NORM_EPSILON: f32 = 1.0e-6;
const CONTRACTION_PART_WIDTH: usize = 2048;
const ROWS_PER_LOOKUP_TABLE: usize = 8;
pub(crate) const RECURRENCE_CHUNK_TOKEN_COUNT: usize = 64;

pub(crate) const DELTANET_MIXER_SHAPE: DeltaNetMixerShape = DeltaNetMixerShape {
    heads: GatedDeltaHeads {
        head_count: 16,
        key_dimension: 128,
        value_dimension: 128,
    },
    key_head_count: 16,
    convolution_kernel_width: 4,
    recurrence_chunk_token_count: RECURRENCE_CHUNK_TOKEN_COUNT,
};

/// Bonsai 2B's layer sizes for a program reading `token_count` tokens.
pub(crate) fn bonsai_layer_shape(token_count: usize) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_channels: HIDDEN_CHANNELS,
        intermediate_channels: INTERMEDIATE_CHANNELS,
        rotation_block_size: ROTATION_BLOCK_SIZE,
        rms_norm_epsilon: RMS_NORM_EPSILON,
        token_count,
    }
}

/// Every weight of one DeltaNet layer, owned, in the program's form.
pub(crate) struct BonsaiDeltaNetLayer {
    input_norm_gain: Vec<f32>,
    query_key_value_and_gate: Vec<SharedLookupTables>,
    update_logit_weight: Vec<f32>,
    decay_input_weight: Vec<f32>,
    decay_rate_logarithm: Vec<f32>,
    decay_interval_bias: Vec<f32>,
    convolution_weight: Vec<f32>,
    head_norm_gain: Vec<f32>,
    output_projection: Vec<SharedLookupTables>,
    hidden_signs: Vec<f32>,
    value_signs: Vec<f32>,
    mlp: BonsaiMlp,
    /// The same projections dense in f32, for the fp32 reference.
    dense_projections: DenseProjections,
    /// Weights a lookup table could not hold exactly; zero on Bonsai 2B.
    pub(crate) merged_weight_count: usize,
}

/// Row-major f32 projections in the order the lookup tables stack them.
struct DenseProjections {
    query_key_value_and_gate: Vec<f32>,
    output_projection: Vec<f32>,
}

/// One layer's MLP, which DeltaNet and full-attention layers hold alike.
pub(crate) struct BonsaiMlp {
    post_mixer_norm_gain: Vec<f32>,
    gate_and_up: Vec<SharedLookupTables>,
    down: Vec<SharedLookupTables>,
    hidden_signs: Vec<f32>,
    intermediate_signs: Vec<f32>,
    dense_gate_and_up: Vec<f32>,
    dense_down: Vec<f32>,
    pub(crate) merged_weight_count: usize,
}

impl BonsaiMlp {
    pub(crate) fn read(checkpoint: &mut TernaryCheckpoint, layer_index: usize) -> Self {
        let mlp = checkpoint.mlp_layer(layer_index);
        // One rotation serves the gate and the up projection, which holds
        // only because the checkpoint gives them the same signs.
        assert_eq!(mlp.gate.signs, mlp.up.signs);
        let (gate_and_up, gate_and_up_merges) = lookup_table_parts(&[&mlp.gate, &mlp.up]);
        let (down, down_merges) = lookup_table_parts(&[&mlp.down]);
        Self {
            post_mixer_norm_gain: checkpoint
                .layer_values(layer_index, "post_attention_layernorm.weight"),
            gate_and_up,
            down,
            dense_gate_and_up: dense_rows(&[&mlp.gate, &mlp.up]),
            dense_down: dense_rows(&[&mlp.down]),
            hidden_signs: mlp.gate.signs,
            intermediate_signs: mlp.down.signs,
            merged_weight_count: gate_and_up_merges + down_merges,
        }
    }

    pub(crate) fn weights(&self) -> DecoderMlpWeights<'_> {
        DecoderMlpWeights {
            post_mixer_norm_gain: &self.post_mixer_norm_gain,
            gate_and_up: &self.gate_and_up,
            down: &self.down,
            hidden_signs: &self.hidden_signs,
            intermediate_signs: &self.intermediate_signs,
        }
    }

    pub(crate) fn reference_weights(&self) -> MlpReferenceWeights<'_> {
        MlpReferenceWeights {
            post_mixer_norm_gain: &self.post_mixer_norm_gain,
            gate_and_up: &self.dense_gate_and_up,
            down: &self.dense_down,
            hidden_signs: &self.hidden_signs,
            intermediate_signs: &self.intermediate_signs,
        }
    }
}

impl BonsaiDeltaNetLayer {
    pub(crate) fn read(checkpoint: &mut TernaryCheckpoint, layer_index: usize) -> Self {
        let query_key_value = checkpoint.projection(layer_index, "linear_attn.in_proj_qkv");
        let output_gate = checkpoint.projection(layer_index, "linear_attn.in_proj_z");
        let output_projection = checkpoint.projection(layer_index, "linear_attn.out_proj");
        let mlp = BonsaiMlp::read(checkpoint, layer_index);
        // One rotation serves every projection reading the same activation,
        // which holds only because the checkpoint gives them the same signs.
        assert_eq!(query_key_value.signs, output_gate.signs);
        assert_eq!(query_key_value.signs, mlp.hidden_signs);
        let (query_key_value_and_gate, mixer_input_merges) =
            lookup_table_parts(&[&query_key_value, &output_gate]);
        let (output_parts, output_merges) = lookup_table_parts(&[&output_projection]);
        let dense_projections = DenseProjections {
            query_key_value_and_gate: dense_rows(&[&query_key_value, &output_gate]),
            output_projection: dense_rows(&[&output_projection]),
        };
        Self {
            input_norm_gain: checkpoint.layer_values(layer_index, "input_layernorm.weight"),
            update_logit_weight: checkpoint
                .layer_values(layer_index, "linear_attn.in_proj_b.weight"),
            decay_input_weight: checkpoint
                .layer_values(layer_index, "linear_attn.in_proj_a.weight"),
            decay_rate_logarithm: checkpoint.layer_values(layer_index, "linear_attn.A_log"),
            decay_interval_bias: checkpoint.layer_values(layer_index, "linear_attn.dt_bias"),
            convolution_weight: checkpoint.layer_values(layer_index, "linear_attn.conv1d.weight"),
            head_norm_gain: checkpoint.layer_values(layer_index, "linear_attn.norm.weight"),
            query_key_value_and_gate,
            output_projection: output_parts,
            hidden_signs: query_key_value.signs,
            value_signs: output_projection.signs,
            merged_weight_count: mixer_input_merges + output_merges + mlp.merged_weight_count,
            mlp,
            dense_projections,
        }
    }

    pub(crate) fn weights(&self) -> DeltaNetLayerWeights<'_> {
        DeltaNetLayerWeights {
            input_norm_gain: &self.input_norm_gain,
            mixer: DeltaNetMixerWeights {
                query_key_value_and_gate: &self.query_key_value_and_gate,
                update_logit_weight: &self.update_logit_weight,
                decay_input_weight: &self.decay_input_weight,
                decay_rate_logarithm: &self.decay_rate_logarithm,
                decay_interval_bias: &self.decay_interval_bias,
                convolution_weight: &self.convolution_weight,
                head_norm_gain: &self.head_norm_gain,
                output_projection: &self.output_projection,
                hidden_signs: &self.hidden_signs,
                value_signs: &self.value_signs,
            },
            mlp: self.mlp.weights(),
        }
    }
}

/// The same weights for the fp32 reference, projections dense.
impl BonsaiDeltaNetLayer {
    pub(crate) fn reference_weights(&self) -> DeltaNetLayerReferenceWeights<'_> {
        let mlp = self.mlp.reference_weights();
        DeltaNetLayerReferenceWeights {
            input_norm_gain: &self.input_norm_gain,
            post_mixer_norm_gain: mlp.post_mixer_norm_gain,
            query_key_value_and_gate: &self.dense_projections.query_key_value_and_gate,
            update_logit_weight: &self.update_logit_weight,
            decay_input_weight: &self.decay_input_weight,
            decay_rate_logarithm: &self.decay_rate_logarithm,
            decay_interval_bias: &self.decay_interval_bias,
            convolution_weight: &self.convolution_weight,
            head_norm_gain: &self.head_norm_gain,
            output_projection: &self.dense_projections.output_projection,
            gate_and_up: mlp.gate_and_up,
            down: mlp.down,
            hidden_signs: &self.hidden_signs,
            value_signs: &self.value_signs,
            intermediate_signs: mlp.intermediate_signs,
        }
    }
}

/// Bonsai 2B's layer sizes for the fp32 reference over `token_count` tokens.
pub(crate) fn bonsai_reference_shape(token_count: usize) -> DeltaNetLayerReferenceShape {
    DeltaNetLayerReferenceShape {
        hidden_channels: HIDDEN_CHANNELS,
        intermediate_channels: INTERMEDIATE_CHANNELS,
        head_count: DELTANET_MIXER_SHAPE.heads.head_count,
        head_dimension: DELTANET_MIXER_SHAPE.heads.key_dimension,
        convolution_kernel_width: DELTANET_MIXER_SHAPE.convolution_kernel_width,
        rotation_block_size: ROTATION_BLOCK_SIZE,
        rms_norm_epsilon: RMS_NORM_EPSILON,
        token_count,
    }
}

/// The projections' rows stacked in order as f32.
pub(crate) fn dense_rows(projections: &[&TernaryProjection]) -> Vec<f32> {
    let mut stacked_rows = Vec::new();
    for projection in projections {
        stacked_rows.extend(f16_bits_slice_to_f32(&projection.fp16_weights()));
    }
    stacked_rows
}

/// The projections' rows stacked in order, cut into contraction parts of
/// `CONTRACTION_PART_WIDTH` inputs, each encoded as shared lookup tables.
/// Returns the parts and how many weights their tables merged.
pub(crate) fn lookup_table_parts(
    projections: &[&TernaryProjection],
) -> (Vec<SharedLookupTables>, usize) {
    let input_channels = projections[0].input_channels;
    let mut stacked_rows = Vec::new();
    let mut row_count = 0;
    for projection in projections {
        assert_eq!(projection.input_channels, input_channels);
        stacked_rows.extend(projection.fp16_weights());
        row_count += projection.row_count;
    }
    let mut parts = Vec::new();
    let mut merged_weight_count = 0;
    for first_column in (0..input_channels).step_by(CONTRACTION_PART_WIDTH) {
        let part_width = CONTRACTION_PART_WIDTH.min(input_channels - first_column);
        let mut part_rows = Vec::with_capacity(row_count * part_width);
        for row in stacked_rows.chunks_exact(input_channels) {
            part_rows.extend_from_slice(&row[first_column..first_column + part_width]);
        }
        let part_tables = SharedLookupTables::from_fp16_weights(
            &part_rows,
            row_count,
            part_width,
            ROWS_PER_LOOKUP_TABLE,
        )
        .expect("a Bonsai contraction part encodes as shared lookup tables");
        merged_weight_count += part_tables.merged_weight_count;
        parts.push(part_tables);
    }
    (parts, merged_weight_count)
}
