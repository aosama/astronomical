//! Shared CoreML8 `1x1 conv` linear projection stage for Apple Neural Engine
//! programs (issues #3660, #3661): dense FP16 or `DynW8` (`W8A8` per-channel
//! signed `int8` weights with dynamic per-token peak rescaling) plus equal-part
//! channel contraction splitting.
//!
//! Splitting deep contractions (`4,096 -> 2,048`, `4,352 -> 1,152`, `4,608 -> ...`)
//! into `<= 2,048`-channel parts keeps ANE on its full systolic rate (`~18.6 TFLOP/s`
//! FP16 / `25–31 TOPS` INT8 vs `~9.6 TFLOP/s` unsplit at `4,096`). Using MIL's
//! equal-part `split` rather than multiple nonzero-offset `slice_by_size` ops avoids
//! an Apple Silicon ANE compiler misread of channel offsets (`cosine 1.0000 -> 0.9231`).

use thiserror::Error;

use super::lut4_quantization::emit_output_grouped_lut_weight;
use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_compression::SubByteLutBits;
use super::mil_graph_operations::{BinaryOperation, Reduction, UnaryOperation};
use super::mil_graph_quantization::SymmetricInt8Weights;
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

/// Deepest `1x1 conv` contraction that runs at Apple Neural Engine's full
/// systolic rate before hitting the deep-contraction throughput cliff.
pub const DEFAULT_CONTRACTION_PART_WIDTH: usize = 2_048;

/// Symmetric `int8` quantization scale for activations normalized to `[-1, 1]`.
const DYNAMIC_W8A8_UNIT_INT8_SCALE: f32 = 1.0 / 127.0;

/// Exact fp16 power-of-two floor well above smallest normal fp16 (`6.1e-5`),
/// preventing division-by-zero or subnormal underflow on silent tokens/patches.
const DYNAMIC_W8A8_PEAK_FLOOR: f32 = 1.0 / 1024.0;

/// Weight and activation precision for a baked `1x1 conv` linear stage on ANE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinearProjectionEncoding {
    /// Dense FP16 weight blobs and FP16 activations. Lossless baseline and
    /// required on M1 (`A13`), where CoreML8 `int8` folds back to fp16.
    #[default]
    DenseFp16,
    /// CoreML8 `W8A8` (`constexpr_affine_dequantize` per-channel signed `int8`
    /// weights with dynamic per-token peak rescaling into `[-1, 1]`). Activates
    /// ANE's `25–31 TOPS` INT8 systolic array on M2+ (`A14+`) with zero calibration.
    DynamicW8A8,
    /// CoreML8 `W8A8` (`constexpr_affine_dequantize` per-channel signed `int8`
    /// weights) expecting caller-pre-scaled `[-1, 1]` fp16 inputs so the ANE
    /// skips `abs -> reduce_max -> max -> divide -> mul` and executes only
    /// `quantize_dequantize_int8 -> split -> 1x1 conv_int8 -> add` (`5` ops,
    /// `~0.44 ms` per `512`-token `4096->2048` tile vs `~0.65 ms` for in-ANE
    /// `DynamicW8A8`, issue #3661). Caller restores the per-token peak on GPU.
    PreScaledW8A8,
    /// Output-channel-grouped 4-bit Lloyd-Max LUT palettization
    /// (`constexpr_lut_to_dense`, `lut_shape = [out_ch / rows_per_table, 1, 1, 1, 16, 1]`)
    /// with lossless FP16 activations (#3690). Streams natively on Apple Silicon
    /// M1–M6 (`off_ane == 0`) at `~4x` smaller weight footprint than FP16.
    Lut4OutputGroup { rows_per_table: usize },
}

/// Row-major `[output_channels, input_channels]` weight source for a linear stage.
#[derive(Clone, Copy, Debug)]
pub enum LinearWeightSource<'weights> {
    Fp16(&'weights [u16]),
    F32(&'weights [f32]),
}

impl LinearWeightSource<'_> {
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Fp16(values) => values.len(),
            Self::F32(values) => values.len(),
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Why a linear projection MIL stage could not be emitted.
#[derive(Debug, Error)]
pub enum LinearProjectionError {
    #[error(transparent)]
    MilGraph(#[from] MilGraphError),
    #[error("invalid linear projection shape: {reason}")]
    InvalidShape { reason: &'static str },
    #[error("weight element count {actual} does not match expected {expected}")]
    WeightLengthMismatch { expected: usize, actual: usize },
}

/// Emits one bias-free `[1, input_channels, 1, S] -> [1, output_channels, 1, S]`
/// linear projection stage using `encoding` and equal-part contraction splitting.
pub fn append_linear_projection(
    graph: &mut MilGraph,
    input: &GraphValue,
    weights: LinearWeightSource<'_>,
    output_channels: usize,
    input_channels: usize,
    encoding: LinearProjectionEncoding,
    contraction_part_width: usize,
) -> Result<GraphValue, LinearProjectionError> {
    validate_linear_stage_inputs(
        weights,
        output_channels,
        input_channels,
        contraction_part_width,
    )?;
    let (stage_input, dynamic_peak) = prepare_stage_input(graph, input, encoding)?;
    let projected = emit_split_conv_accumulation(
        graph,
        &stage_input,
        weights,
        output_channels,
        input_channels,
        encoding,
        contraction_part_width,
    )?;
    match dynamic_peak {
        Some(peak) => Ok(graph.binary(BinaryOperation::Multiply, &projected, &peak)?),
        None => Ok(projected),
    }
}

/// Finds the smallest number of equal parts dividing `input_channels` whose
/// part width is at most `max_part_width` (staying 64-aligned whenever
/// `input_channels` is). Falls back to 1 part if no divisor yields parts >= 64.
#[must_use]
pub fn equal_contraction_part_count(input_channels: usize, max_part_width: usize) -> usize {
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

fn validate_linear_stage_inputs(
    weights: LinearWeightSource<'_>,
    output_channels: usize,
    input_channels: usize,
    contraction_part_width: usize,
) -> Result<(), LinearProjectionError> {
    if output_channels == 0 || input_channels == 0 {
        return Err(LinearProjectionError::InvalidShape {
            reason: "output_channels and input_channels must be positive",
        });
    }
    if contraction_part_width == 0 {
        return Err(LinearProjectionError::InvalidShape {
            reason: "contraction_part_width must be positive",
        });
    }
    let expected =
        output_channels
            .checked_mul(input_channels)
            .ok_or(LinearProjectionError::InvalidShape {
                reason: "projection weight element count overflowed",
            })?;
    if weights.len() != expected {
        return Err(LinearProjectionError::WeightLengthMismatch {
            expected,
            actual: weights.len(),
        });
    }
    Ok(())
}

fn prepare_stage_input(
    graph: &mut MilGraph,
    input: &GraphValue,
    encoding: LinearProjectionEncoding,
) -> Result<(GraphValue, Option<GraphValue>), LinearProjectionError> {
    match encoding {
        LinearProjectionEncoding::DenseFp16 | LinearProjectionEncoding::Lut4OutputGroup { .. } => {
            Ok((input.clone(), None))
        }
        LinearProjectionEncoding::PreScaledW8A8 => {
            let quantized_input =
                graph.quantize_dequantize_int8(input, DYNAMIC_W8A8_UNIT_INT8_SCALE)?;
            Ok((quantized_input, None))
        }
        LinearProjectionEncoding::DynamicW8A8 => {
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
    weights: LinearWeightSource<'_>,
    output_channels: usize,
    input_channels: usize,
    encoding: LinearProjectionEncoding,
    contraction_part_width: usize,
) -> Result<GraphValue, LinearProjectionError> {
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
            weights,
            MatrixColumnSlice {
                output_channels,
                input_channels,
                column_start,
                part_width,
            },
            encoding,
        )?;
        let part_output = graph.convolution(part_input, &kernel, [0, 0, 0, 0], 1)?;
        accumulated = Some(match accumulated {
            None => part_output,
            Some(prior) => graph.binary(BinaryOperation::Add, &prior, &part_output)?,
        });
    }

    accumulated.ok_or(LinearProjectionError::InvalidShape {
        reason: "projection must emit at least one contraction part",
    })
}

#[derive(Clone, Copy)]
struct MatrixColumnSlice {
    output_channels: usize,
    input_channels: usize,
    column_start: usize,
    part_width: usize,
}

fn emit_weight_part(
    graph: &mut MilGraph,
    weights: LinearWeightSource<'_>,
    slice: MatrixColumnSlice,
    encoding: LinearProjectionEncoding,
) -> Result<GraphValue, LinearProjectionError> {
    match encoding {
        LinearProjectionEncoding::DenseFp16 => {
            let sliced_fp16 = slice_weight_columns_as_fp16(weights, slice);
            Ok(graph.fp16_weight_blob(
                &[slice.output_channels, slice.part_width, 1, 1],
                &sliced_fp16,
            )?)
        }
        LinearProjectionEncoding::DynamicW8A8 | LinearProjectionEncoding::PreScaledW8A8 => {
            let sliced_f32 = slice_weight_columns_as_f32(weights, slice);
            let quantized = SymmetricInt8Weights::quantize_per_channel(
                &sliced_f32,
                slice.output_channels,
                slice.part_width,
            )
            .map_err(|_| LinearProjectionError::InvalidShape {
                reason: "failed to quantize linear projection weights to symmetric int8",
            })?;
            Ok(graph.affine_dequantize_int8_weight(&quantized))
        }
        LinearProjectionEncoding::Lut4OutputGroup { rows_per_table } => {
            let sliced_f32 = slice_weight_columns_as_f32(weights, slice);
            emit_output_grouped_lut_weight(
                graph,
                &sliced_f32,
                slice.output_channels,
                slice.part_width,
                SubByteLutBits::Bits4,
                rows_per_table,
            )
            .map_err(|err| match err {
                Ok(graph_error) => LinearProjectionError::MilGraph(graph_error),
                Err(reason) => LinearProjectionError::InvalidShape { reason },
            })
        }
    }
}

fn slice_columns_with<Src, Dst, MapFn>(
    values: &[Src],
    slice: MatrixColumnSlice,
    map_element: MapFn,
) -> Vec<Dst>
where
    Src: Copy,
    MapFn: Fn(Src) -> Dst,
{
    let mut part_weights = Vec::with_capacity(slice.output_channels * slice.part_width);
    for row_weights in values.chunks_exact(slice.input_channels) {
        part_weights.extend(
            row_weights[slice.column_start..slice.column_start + slice.part_width]
                .iter()
                .map(|&element| map_element(element)),
        );
    }
    part_weights
}

fn slice_weight_columns_as_fp16(
    weights: LinearWeightSource<'_>,
    slice: MatrixColumnSlice,
) -> Vec<u16> {
    match weights {
        LinearWeightSource::Fp16(values)
            if slice.column_start == 0 && slice.part_width == slice.input_channels =>
        {
            values.to_vec()
        }
        LinearWeightSource::Fp16(values) => {
            slice_columns_with(values, slice, std::convert::identity)
        }
        LinearWeightSource::F32(values) => slice_columns_with(values, slice, f32_to_f16_bits),
    }
}

fn slice_weight_columns_as_f32(
    weights: LinearWeightSource<'_>,
    slice: MatrixColumnSlice,
) -> Vec<f32> {
    match weights {
        LinearWeightSource::F32(values)
            if slice.column_start == 0 && slice.part_width == slice.input_channels =>
        {
            values.to_vec()
        }
        LinearWeightSource::F32(values) => {
            slice_columns_with(values, slice, std::convert::identity)
        }
        LinearWeightSource::Fp16(values) => slice_columns_with(values, slice, f16_bits_to_f32),
    }
}

#[cfg(test)]
#[path = "w8a8_linear_projection_tests.rs"]
mod tests;
