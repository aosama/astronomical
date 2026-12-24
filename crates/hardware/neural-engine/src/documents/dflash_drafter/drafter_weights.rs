//! Weight structures and ANE-compatible linear encoders for the DFlash2 drafter.

use super::drafter_shape::{DFlashDrafterError, DFlashDrafterShape, DrafterWeightEncoding};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_compression::{LutWeightSpec, SubByteLutBits};
use crate::documents::mil_graph_quantization::SymmetricInt8Weights;
use crate::weights::half_precision::{f16_bits_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits};

const ZERO_PADDING: [usize; 4] = [0, 0, 0, 0];
const SMALLEST_NORMAL_FP16: f32 = 6.103_515_6e-5;

/// Row-major `[output_channels, input_channels]` f32 linear weight matrix.
#[derive(Clone, Debug)]
pub struct DrafterLinearWeight {
    pub output_channels: usize,
    pub input_channels: usize,
    pub row_major_f32: Vec<f32>,
}

impl DrafterLinearWeight {
    pub fn validate(
        &self,
        name: &'static str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<(), DFlashDrafterError> {
        let expected_len = expected_out * expected_in;
        if self.output_channels != expected_out
            || self.input_channels != expected_in
            || self.row_major_f32.len() != expected_len
        {
            return Err(DFlashDrafterError::WeightLength {
                name,
                expected: expected_len,
                actual: self.row_major_f32.len(),
            });
        }
        Ok(())
    }
}

/// Weights for one DFlash2 grouped dynamic causal convolution pair (attention or MLP).
#[derive(Clone, Debug)]
pub struct DrafterConvWeights {
    /// Flattened `[2, conv_kernel_size, hidden_size]` f32 base kernel.
    pub base_kernel: Vec<f32>,
    /// `[2 * conv_kernel_size * conv_group_count, hidden_size]` dynamic kernel projection.
    pub kernel_projection: DrafterLinearWeight,
}

/// All weights for one DFlash2 transformer layer.
#[derive(Clone, Debug)]
pub struct DrafterLayerWeights {
    pub input_norm_gain: Vec<f32>,
    pub post_attention_norm_gain: Vec<f32>,
    pub query_projection: DrafterLinearWeight,
    pub key_projection: DrafterLinearWeight,
    pub value_projection: DrafterLinearWeight,
    pub output_projection: DrafterLinearWeight,
    pub query_head_norm_gain: Vec<f32>,
    pub key_head_norm_gain: Vec<f32>,
    pub gate_projection: DrafterLinearWeight,
    pub up_projection: DrafterLinearWeight,
    pub down_projection: DrafterLinearWeight,
    pub attention_conv: DrafterConvWeights,
    pub mlp_conv: DrafterConvWeights,
}

/// Full weights required to compile one multifunction `drafter.mlmodelc` package.
#[derive(Clone, Debug)]
pub struct DFlashDrafterPackageWeights {
    /// One `[hidden_size, hidden_size]` slice of `fc.weight` per tapped target layer.
    pub tap_fusion_parts: Vec<DrafterLinearWeight>,
    pub tap_fusion_norm_gain: Vec<f32>,
    pub layers: Vec<DrafterLayerWeights>,
    pub final_norm_gain: Vec<f32>,
    /// Optional `[selector_rank, hidden_size]` projection feeding host Q8 codebooks.
    pub selector_hidden_projection: Option<DrafterLinearWeight>,
}

impl DFlashDrafterPackageWeights {
    pub fn validate(&self, shape: &DFlashDrafterShape) -> Result<(), DFlashDrafterError> {
        shape.validate()?;
        if self.tap_fusion_parts.len() != shape.target_tap_count {
            return Err(DFlashDrafterError::WeightLength {
                name: "tap_fusion_parts",
                expected: shape.target_tap_count,
                actual: self.tap_fusion_parts.len(),
            });
        }
        for part in &self.tap_fusion_parts {
            part.validate("fc.weight_part", shape.hidden_size, shape.hidden_size)?;
        }
        validate_vector(
            "hidden_norm.weight",
            &self.tap_fusion_norm_gain,
            shape.hidden_size,
        )?;
        validate_vector("norm.weight", &self.final_norm_gain, shape.hidden_size)?;
        if self.layers.len() != shape.layer_count() {
            return Err(DFlashDrafterError::LayerCountMismatch {
                expected: shape.layer_count(),
                actual: self.layers.len(),
            });
        }
        for layer in &self.layers {
            validate_layer_weights(layer, shape)?;
        }
        if let Some(rank) = shape.selector_rank {
            let Some(proj) = self.selector_hidden_projection.as_ref() else {
                return Err(DFlashDrafterError::MissingSelectorProjection(rank));
            };
            proj.validate(
                "candidate_selector.hidden_projection",
                rank,
                shape.hidden_size,
            )?;
        }
        Ok(())
    }
}

fn validate_layer_weights(
    layer: &DrafterLayerWeights,
    shape: &DFlashDrafterShape,
) -> Result<(), DFlashDrafterError> {
    let h = shape.hidden_size;
    let q = shape.query_channels();
    let kv = shape.key_value_channels();
    let inter = shape.intermediate_size;
    validate_vector("input_layernorm.weight", &layer.input_norm_gain, h)?;
    validate_vector(
        "post_attention_layernorm.weight",
        &layer.post_attention_norm_gain,
        h,
    )?;
    validate_vector(
        "q_norm.weight",
        &layer.query_head_norm_gain,
        shape.head_dimension,
    )?;
    validate_vector(
        "k_norm.weight",
        &layer.key_head_norm_gain,
        shape.head_dimension,
    )?;
    layer.query_projection.validate("q_proj", q, h)?;
    layer.key_projection.validate("k_proj", kv, h)?;
    layer.value_projection.validate("v_proj", kv, h)?;
    layer.output_projection.validate("o_proj", h, q)?;
    layer.gate_projection.validate("gate_proj", inter, h)?;
    layer.up_projection.validate("up_proj", inter, h)?;
    layer.down_projection.validate("down_proj", h, inter)?;
    validate_conv_weights(&layer.attention_conv, shape)?;
    validate_conv_weights(&layer.mlp_conv, shape)?;
    Ok(())
}

fn validate_conv_weights(
    conv: &DrafterConvWeights,
    shape: &DFlashDrafterShape,
) -> Result<(), DFlashDrafterError> {
    let expected_base = 2 * shape.conv_kernel_size * shape.hidden_size;
    validate_vector("conv.base_kernel", &conv.base_kernel, expected_base)?;
    conv.kernel_projection.validate(
        "conv.kernel_projection",
        shape.predicted_kernel_channels(),
        shape.hidden_size,
    )
}

fn validate_vector(
    name: &'static str,
    values: &[f32],
    expected: usize,
) -> Result<(), DFlashDrafterError> {
    if values.len() != expected {
        return Err(DFlashDrafterError::WeightLength {
            name,
            expected,
            actual: values.len(),
        });
    }
    Ok(())
}

/// Applies `weight` as a 1x1 convolution over `[1, input_channels, 1, tokens]`
/// using `encoding` so the weight remains compressed and 100% on ANE.
pub(super) fn drafter_linear_conv1x1(
    graph: &mut MilGraph,
    activations: &GraphValue,
    weight: &DrafterLinearWeight,
    encoding: DrafterWeightEncoding,
) -> Result<GraphValue, DFlashDrafterError> {
    let encoded_weight = encode_drafter_weight(graph, weight, encoding)?;
    Ok(graph.convolution(activations, &encoded_weight, ZERO_PADDING, 1)?)
}

fn encode_drafter_weight(
    graph: &mut MilGraph,
    weight: &DrafterLinearWeight,
    encoding: DrafterWeightEncoding,
) -> Result<GraphValue, DFlashDrafterError> {
    match encoding {
        DrafterWeightEncoding::Fp16 => {
            let fp16_values = f32_slice_to_f16_bits(&weight.row_major_f32);
            Ok(graph.fp16_weight_blob(
                &[weight.output_channels, weight.input_channels, 1, 1],
                &fp16_values,
            )?)
        }
        DrafterWeightEncoding::SymmetricInt8 => {
            let quantized = SymmetricInt8Weights::quantize_per_channel(
                &weight.row_major_f32,
                weight.output_channels,
                weight.input_channels,
            )?;
            Ok(graph.symmetric_int8_weight(&quantized))
        }
        DrafterWeightEncoding::Lut4OutputGroup { rows_per_table } => {
            encode_output_grouped_lut_weight(graph, weight, SubByteLutBits::Bits4, rows_per_table)
        }
        DrafterWeightEncoding::Lut6OutputGroup { rows_per_table } => {
            encode_output_grouped_lut_weight(graph, weight, SubByteLutBits::Bits6, rows_per_table)
        }
    }
}

/// Encodes `[output_channels, input_channels, 1, 1]` using uniform per-output-group
/// `constexpr_lut_to_dense` (`lut_shape = [group_count, 1, 1, 1, 2^bits, 1]`),
/// falling back to `SymmetricInt8` if `rows_per_table` does not divide `output_channels`.
fn encode_output_grouped_lut_weight(
    graph: &mut MilGraph,
    weight: &DrafterLinearWeight,
    code_bits: SubByteLutBits,
    rows_per_table: usize,
) -> Result<GraphValue, DFlashDrafterError> {
    let out_ch = weight.output_channels;
    let in_ch = weight.input_channels;
    if rows_per_table == 0 || !out_ch.is_multiple_of(rows_per_table) {
        let quantized =
            SymmetricInt8Weights::quantize_per_channel(&weight.row_major_f32, out_ch, in_ch)?;
        return Ok(graph.symmetric_int8_weight(&quantized));
    }
    let group_count = out_ch / rows_per_table;
    let entry_count = code_bits.entry_count();
    let max_code = (entry_count - 1) as f32;
    let elements_per_group = rows_per_table * in_ch;
    let mut indices = Vec::with_capacity(out_ch * in_ch);
    let mut lut_fp16 = Vec::with_capacity(group_count * entry_count);

    for group_slice in weight.row_major_f32.chunks_exact(elements_per_group) {
        let (min_val, max_val) = slice_min_max(group_slice);
        let scale = ((max_val - min_val) / max_code).max(SMALLEST_NORMAL_FP16);
        let fp16_min = f16_bits_to_f32(f32_to_f16_bits(min_val));
        let fp16_scale = f16_bits_to_f32(f32_to_f16_bits(scale));
        for entry in 0..entry_count {
            lut_fp16.push(f32_to_f16_bits(fp16_min + fp16_scale * (entry as f32)));
        }
        for &val in group_slice {
            let code = ((val - fp16_min) / fp16_scale).round().clamp(0.0, max_code) as u8;
            indices.push(code);
        }
    }

    let indices_dims = [out_ch, in_ch, 1, 1];
    let lut_dims = [group_count, 1, 1, 1, entry_count, 1];
    Ok(graph.lut_to_dense_weight(&LutWeightSpec {
        indices_dimensions: &indices_dims,
        indices: &indices,
        code_bits,
        lut_dimensions: &lut_dims,
        lut_fp16: &lut_fp16,
        vector_axis: None,
    })?)
}

pub(crate) fn slice_min_max(values: &[f32]) -> (f32, f32) {
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for &value in values {
        if value < min_val {
            min_val = value;
        }
        if value > max_val {
            max_val = value;
        }
    }
    (min_val, max_val)
}
