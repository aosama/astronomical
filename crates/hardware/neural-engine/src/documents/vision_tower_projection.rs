//! Linear 1×1 convolution stages for the pure-ANE Vision Transformer tower
//! (issue #3660): dense FP16 or CoreML8 `DynW8` (`W8A8` per-channel signed INT8
//! weights with dynamic per-patch activation rescaling) and automatic
//! contraction splitting at `2,048` input channels.
//!
//! Splitting deep contractions (`mlp.linear_fc2` at `4,352 -> 1,152`,
//! `merger.linear_fc1` / `fc2` at `4,608 -> ...`) into `<= 2,048`-channel
//! parts avoids ANE's `~2x` deep-contraction throughput cliff while keeping
//! every slice offset along channel axis `1` (`begin[last] == 0`).

use super::mil_graph::{GraphValue, MilGraph};
use super::mil_graph_operations::{BinaryOperation, Reduction, UnaryOperation};
use super::mil_graph_quantization::SymmetricInt8Weights;
use super::vision_tower::{VisionAffineWeights, VisionTowerError};
use super::vision_tower_attention::VisionAttentionTiling;
use crate::weights::half_precision::f16_bits_to_f32;

/// Deepest `1x1 conv` contraction that runs at Apple Neural Engine's full
/// systolic rate (`~18.6 TFLOP/s` FP16 / `25–31 TOPS` INT8 vs `~9.6 TFLOP/s`
/// unsplit at `4,096`).
pub const DEFAULT_VISION_CONTRACTION_PART_WIDTH: usize = 2_048;

/// Symmetric `int8` quantization scale for activations normalized to `[-1, 1]`.
const DYNAMIC_W8A8_UNIT_INT8_SCALE: f32 = 1.0 / 127.0;

/// Exact fp16 power-of-two floor well above smallest normal fp16 (`6.1e-5`),
/// preventing division-by-zero or subnormal underflow on silent patches.
const DYNAMIC_W8A8_PEAK_FLOOR: f32 = 1.0 / 1024.0;

/// Weight and activation encoding for Vision Transformer linear projections on ANE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionProjectionEncoding {
    /// Dense FP16 weight blobs and FP16 activations (`0.83 GB` for 27-block Qwen4 ViT).
    /// Lossless baseline and required for M1 (`A13`), where `int8` folds back to fp16.
    #[default]
    DenseFp16,
    /// CoreML8 `W8A8` (`constexpr_affine_dequantize` per-channel signed `int8`
    /// weights with dynamic per-patch peak rescaling into `[-1, 1]`, `0.42 GB`
    /// for 27-block Qwen4 ViT). Activates ANE's `25–31 TOPS` INT8 systolic path
    /// on M2+ (`A14+`) without calibration.
    DynamicW8A8,
}

/// Complete compilation options for building a Vision Transformer multifunction MIL package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionTowerBuildOptions {
    pub attention_tiling: VisionAttentionTiling,
    pub projection_encoding: VisionProjectionEncoding,
    pub contraction_part_width: usize,
}

impl Default for VisionTowerBuildOptions {
    fn default() -> Self {
        Self {
            attention_tiling: VisionAttentionTiling::default(),
            projection_encoding: VisionProjectionEncoding::DenseFp16,
            contraction_part_width: DEFAULT_VISION_CONTRACTION_PART_WIDTH,
        }
    }
}

impl VisionTowerBuildOptions {
    pub(crate) fn validate(self) -> Result<(), VisionTowerError> {
        self.attention_tiling.validate()?;
        if self.contraction_part_width == 0 {
            return Err(VisionTowerError::InvalidShape {
                reason: "vision contraction_part_width must be positive",
            });
        }
        Ok(())
    }
}

/// Emits one `[1, input_channels, 1, P] -> [1, output_channels, 1, P]` linear
/// projection plus fp16 bias using `encoding`, splitting contractions wider
/// than `contraction_part_width` into channel-axis slices accumulated in fp16.
pub(crate) fn append_vision_affine_projection(
    graph: &mut MilGraph,
    input: &GraphValue,
    weights: VisionAffineWeights<'_>,
    output_channels: usize,
    input_channels: usize,
    encoding: VisionProjectionEncoding,
    contraction_part_width: usize,
) -> Result<GraphValue, VisionTowerError> {
    let (stage_input, dynamic_peak) = prepare_projection_input(graph, input, encoding)?;
    let projected = emit_split_conv_accumulation(
        graph,
        &stage_input,
        weights.weight_fp16,
        output_channels,
        input_channels,
        encoding,
        contraction_part_width,
    )?;
    let rescaled = match dynamic_peak {
        Some(peak) => graph.binary(BinaryOperation::Multiply, &projected, &peak)?,
        None => projected,
    };
    let bias = graph.fp16_weight_blob(&[1, output_channels, 1, 1], weights.bias_fp16)?;
    Ok(graph.binary(BinaryOperation::Add, &rescaled, &bias)?)
}

fn prepare_projection_input(
    graph: &mut MilGraph,
    input: &GraphValue,
    encoding: VisionProjectionEncoding,
) -> Result<(GraphValue, Option<GraphValue>), VisionTowerError> {
    match encoding {
        VisionProjectionEncoding::DenseFp16 => Ok((input.clone(), None)),
        VisionProjectionEncoding::DynamicW8A8 => {
            let absolute_input = graph.unary(UnaryOperation::Abs, input)?;
            let raw_peak = graph.reduce(Reduction::Max, &absolute_input, &[1])?;
            let floor_scalar = graph.fp16_scalar(DYNAMIC_W8A8_PEAK_FLOOR);
            let safe_peak = graph.binary(BinaryOperation::Maximum, &raw_peak, &floor_scalar)?;
            // Multiply by scalar reciprocal rather than dividing across every channel.
            let one_scalar = graph.fp16_scalar(1.0);
            let inverse_peak = graph.binary(BinaryOperation::Divide, &one_scalar, &safe_peak)?;
            let unit_input = graph.binary(BinaryOperation::Multiply, input, &inverse_peak)?;
            let quantized_input =
                graph.quantize_dequantize_int8(&unit_input, DYNAMIC_W8A8_UNIT_INT8_SCALE)?;
            Ok((quantized_input, Some(safe_peak)))
        }
    }
}

fn emit_split_conv_accumulation(
    graph: &mut MilGraph,
    stage_input: &GraphValue,
    weight_fp16: &[u16],
    output_channels: usize,
    input_channels: usize,
    encoding: VisionProjectionEncoding,
    contraction_part_width: usize,
) -> Result<GraphValue, VisionTowerError> {
    // Use MIL's equal-part `split` rather than multiple nonzero-offset
    // `slice_by_size` calls along channel axis 1: on Apple Silicon ANE
    // compilers, multiple offset `slice_by_size` ops feeding 1x1 convolutions
    // inside one fused graph can silently misread channel offsets (measured
    // cosine drop 1.0000 -> 0.9231). Choosing the largest divisor of
    // `input_channels` at or below `contraction_part_width` (e.g. 4,352 -> 4 x
    // 1,088 and 4,608 -> 3 x 1,536, both multiples of 64) keeps every part
    // cleanly aligned and uses one `split` op.
    let part_count = equal_contraction_part_count(input_channels, contraction_part_width);
    let part_width = input_channels / part_count;
    let part_inputs = if part_count == 1 {
        vec![stage_input.clone()]
    } else {
        graph.split(stage_input, 1, part_count)?
    };
    let mut accumulated: Option<GraphValue> = None;

    for (part_index, part_input) in part_inputs.iter().enumerate() {
        let column_start = part_index * part_width;
        let kernel = emit_weight_part(
            graph,
            weight_fp16,
            output_channels,
            input_channels,
            column_start,
            part_width,
            encoding,
        )?;
        let part_output = graph.convolution(part_input, &kernel, [0, 0, 0, 0], 1)?;
        accumulated = Some(match accumulated {
            None => part_output,
            Some(prior) => graph.binary(BinaryOperation::Add, &prior, &part_output)?,
        });
    }

    accumulated.ok_or(VisionTowerError::InvalidShape {
        reason: "vision projection input_channels must be positive",
    })
}

/// Finds the smallest number of equal parts dividing `input_channels` whose
/// part width is at most `max_part_width` (and still a multiple of 64 whenever
/// `input_channels` is). Falls back to 1 part if no divisor yields parts >= 64.
pub(crate) fn equal_contraction_part_count(input_channels: usize, max_part_width: usize) -> usize {
    if input_channels <= max_part_width || max_part_width == 0 {
        return 1;
    }
    let min_parts = input_channels.div_ceil(max_part_width);
    let alignment = if input_channels.is_multiple_of(64) {
        64
    } else {
        1
    };
    for candidate_parts in min_parts..=input_channels {
        if input_channels.is_multiple_of(candidate_parts) {
            let part_width = input_channels / candidate_parts;
            if part_width >= 64 && part_width.is_multiple_of(alignment) {
                return candidate_parts;
            }
        }
    }
    1
}

fn emit_weight_part(
    graph: &mut MilGraph,
    weight_fp16: &[u16],
    output_channels: usize,
    input_channels: usize,
    column_start: usize,
    part_width: usize,
    encoding: VisionProjectionEncoding,
) -> Result<GraphValue, VisionTowerError> {
    let sliced_fp16 = slice_fp16_weight_columns(
        weight_fp16,
        output_channels,
        input_channels,
        column_start,
        part_width,
    );
    match encoding {
        VisionProjectionEncoding::DenseFp16 => {
            Ok(graph.fp16_weight_blob(&[output_channels, part_width, 1, 1], &sliced_fp16)?)
        }
        VisionProjectionEncoding::DynamicW8A8 => {
            let weights_f32: Vec<f32> = sliced_fp16
                .iter()
                .map(|&half_bits| f16_bits_to_f32(half_bits))
                .collect();
            let quantized = SymmetricInt8Weights::quantize_per_channel(
                &weights_f32,
                output_channels,
                part_width,
            )
            .map_err(|_| VisionTowerError::InvalidShape {
                reason: "failed to quantize vision projection weights to symmetric int8",
            })?;
            Ok(graph.affine_dequantize_int8_weight(&quantized))
        }
    }
}

fn slice_fp16_weight_columns(
    row_major_fp16: &[u16],
    output_channels: usize,
    input_channels: usize,
    column_start: usize,
    part_width: usize,
) -> Vec<u16> {
    if column_start == 0 && part_width == input_channels {
        return row_major_fp16.to_vec();
    }
    let mut part_weights = Vec::with_capacity(output_channels * part_width);
    for row_weights in row_major_fp16.chunks_exact(input_channels) {
        part_weights.extend_from_slice(&row_weights[column_start..column_start + part_width]);
    }
    part_weights
}

#[cfg(test)]
#[path = "vision_tower_projection_tests.rs"]
mod tests;
