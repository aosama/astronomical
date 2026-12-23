//! Typed MIL quantization operations for signed INT8 weights and W8A8
//! activation quantization on Apple Neural Engine (issue #3471).
//!
//! Provides:
//! - [`SymmetricInt8Weights`] — per-channel symmetric signed `int8` weight
//!   quantization (`q in [-127, 127]`, `zero_point = 0`).
//! - [`MilGraph::symmetric_int8_weight`] — `constexpr_blockwise_shift_scale`
//!   decoding signed `int8` weights with per-output-channel fp16 scales (zero
//!   offset, native iOS 18 CoreML8 op).
//! - [`MilGraph::affine_dequantize_int8_weight`] — `constexpr_affine_dequantize`
//!   decoding signed `int8` weights with scalar or per-output-channel fp16
//!   scales and `int8(0)` zero point.
//! - [`MilGraph::quantize_fp16_to_int8`], [`MilGraph::dequantize_int8_to_fp16`],
//!   and [`MilGraph::quantize_dequantize_int8`] — MIL `quantize` / `dequantize`
//!   ops for W8A8 activation quantization.
//!
//! # Measured Apple Neural Engine Performance (issue #3471)
//!
//! Real Apple Silicon ANE A/B benchmarks (`CoreMlComputeUnits::CpuAndNeuralEngine`,
//! `off_ane = 0`, 8-layer `2048x2048` projections) establish a sharp width
//! crossover between `S = 128` and `S = 256`:
//! - `S = 128`: `w8a8_affine_ch` (`0.57–0.65 ms`, `13.3–15.1 TOPS`) matches
//!   `dense_fp16` (`0.55–0.66 ms`) while halving weight blob size (`32 MiB` vs
//!   `64 MiB`) and load time (`~110 ms` vs `~175 ms`).
//! - `S = 256`: `w8a8_affine_ch` hits **`0.65 ms` (`26.5 TOPS`, `1.77x` over
//!   FP16)** vs `1.15 ms` (`15.0 TOPS`) for dense FP16.
//! - `S = 512`: `w8a8_affine_ch` hits **`1.03–1.21 ms` (`28.5–33.4 TOPS`,
//!   `1.84x–2.17x` over FP16)** vs `2.22 ms` (`15.4 TOPS`) for dense FP16.
//! - `S = 2048` (`D = 4`): `w8a8_affine_ch` hits **`2.55 ms` (`27.0 TOPS`,
//!   `1.46x` over FP16)** vs `3.71 ms` (`18.5 TOPS`) for dense FP16.
//! - Per-channel `constexpr_affine_dequantize` (`1.027 ms`) is within `1%` of
//!   per-tensor (`1.018 ms`) and ~`2%` faster than `constexpr_blockwise_shift_scale`
//!   (`1.045 ms`), so per-channel `affine_dequantize_int8_weight` is preferred
//!   for W8A8 prefill stacks at `S >= 256`.
//! - Pairing W8A8 with block-128 Walsh-Hadamard rotation on 20x outlier-heavy
//!   activations reduces activation peak `3.07x` (`20.0 -> 6.51`), cutting
//!   relative RMS error `2.31x` (`0.0287 -> 0.0124`) with `cosine = 0.999923`.

use thiserror::Error;

use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_operations::weight_blob_value;
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};
use crate::wire::mil_program::{
    MilDataType, MilOperation, fp16_tensor_value, int8_tensor_value, int32_tensor_value,
    tensor_value_type,
};

const SMALLEST_NORMAL_FP16_BITS: u16 = 0x0400;
const SYMMETRIC_INT8_MAX_MAGNITUDE: f32 = 127.0;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SymmetricInt8WeightError {
    #[error(
        "symmetric int8 weight dimensions must be positive, got {output_channels}x{input_channels}"
    )]
    ZeroDimension {
        output_channels: usize,
        input_channels: usize,
    },
    #[error("expected {expected} weights for {output_channels}x{input_channels}, got {actual}")]
    WeightCountMismatch {
        output_channels: usize,
        input_channels: usize,
        expected: usize,
        actual: usize,
    },
}

/// Row-major `[output_channels, input_channels]` symmetric signed `int8`
/// weights (`q in [-127, 127]`, implicit `zero_point = 0`) with either
/// per-output-channel or per-tensor fp16 scales.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymmetricInt8Weights {
    output_channels: usize,
    input_channels: usize,
    quantized_values: Vec<i8>,
    fp16_scales: Vec<u16>,
    is_per_tensor_scale: bool,
}

impl SymmetricInt8Weights {
    /// Quantizes row-major `[output_channels, input_channels]` weights with one
    /// symmetric fp16 scale per output channel (`scale_c = max(|w_c|) / 127`).
    pub fn quantize_per_channel(
        row_major_weights: &[f32],
        output_channels: usize,
        input_channels: usize,
    ) -> Result<Self, SymmetricInt8WeightError> {
        validate_weight_dimensions(row_major_weights.len(), output_channels, input_channels)?;
        let mut quantized_values = Vec::with_capacity(row_major_weights.len());
        let mut fp16_scales = Vec::with_capacity(output_channels);

        for row_weights in row_major_weights.chunks_exact(input_channels) {
            let fp16_scale = symmetric_fp16_scale(row_weights);
            let decoded_scale = f16_bits_to_f32(fp16_scale);
            fp16_scales.push(fp16_scale);
            for &weight in row_weights {
                quantized_values.push(quantize_symmetric_i8(weight, decoded_scale));
            }
        }
        Ok(Self {
            output_channels,
            input_channels,
            quantized_values,
            fp16_scales,
            is_per_tensor_scale: false,
        })
    }

    /// Quantizes row-major `[output_channels, input_channels]` weights with a
    /// single tensor-wide symmetric fp16 scale (`scale = max(|w|) / 127`).
    pub fn quantize_per_tensor(
        row_major_weights: &[f32],
        output_channels: usize,
        input_channels: usize,
    ) -> Result<Self, SymmetricInt8WeightError> {
        validate_weight_dimensions(row_major_weights.len(), output_channels, input_channels)?;
        let fp16_scale = symmetric_fp16_scale(row_major_weights);
        let decoded_scale = f16_bits_to_f32(fp16_scale);
        let quantized_values = row_major_weights
            .iter()
            .map(|&weight| quantize_symmetric_i8(weight, decoded_scale))
            .collect();
        Ok(Self {
            output_channels,
            input_channels,
            quantized_values,
            fp16_scales: vec![fp16_scale],
            is_per_tensor_scale: true,
        })
    }

    #[must_use]
    pub fn output_channels(&self) -> usize {
        self.output_channels
    }

    #[must_use]
    pub fn input_channels(&self) -> usize {
        self.input_channels
    }

    #[must_use]
    pub fn quantized_values(&self) -> &[i8] {
        &self.quantized_values
    }

    #[must_use]
    pub fn fp16_scales(&self) -> &[u16] {
        &self.fp16_scales
    }

    #[must_use]
    pub fn is_per_tensor_scale(&self) -> bool {
        self.is_per_tensor_scale
    }

    /// Reconstructs fp16 dequantized weights `fp16(scale * q)` row-major.
    #[must_use]
    pub fn dequantized_fp16(&self) -> Vec<u16> {
        let mut dequantized = Vec::with_capacity(self.quantized_values.len());
        for (index, &code) in self.quantized_values.iter().enumerate() {
            let scale_index = if self.is_per_tensor_scale {
                0
            } else {
                index / self.input_channels
            };
            let scale = f16_bits_to_f32(self.fp16_scales[scale_index]);
            dequantized.push(f32_to_f16_bits(scale * f32::from(code)));
        }
        dequantized
    }
}

impl MilGraph {
    /// Decodes a `[output, input, 1, 1]` symmetric signed `int8` convolution
    /// weight via CoreML8 `constexpr_blockwise_shift_scale` (no offset input).
    pub fn symmetric_int8_weight(&mut self, weights: &SymmetricInt8Weights) -> GraphValue {
        let (weight_name, weight_dimensions, data_value) = self.stage_int8_weight_blob(weights);
        let scale_dimensions = if weights.is_per_tensor_scale() {
            [1, 1, 1, 1]
        } else {
            [weights.output_channels(), 1, 1, 1]
        };
        let scale_offset = self.weight_blob_file().append_fp16(weights.fp16_scales());
        let operation = MilOperation::new("constexpr_blockwise_shift_scale", &weight_name)
            .input_value("data", &data_value)
            .input_value(
                "scale",
                &weight_blob_value(MilDataType::Float16, &scale_dimensions, scale_offset),
            );
        self.finish_fp16_weight_operation(weight_name, weight_dimensions, operation)
    }

    /// Decodes a `[output, input, 1, 1]` signed `int8` convolution weight via
    /// MIL `constexpr_affine_dequantize` with symmetric `zero_point = int8(0)`.
    pub fn affine_dequantize_int8_weight(&mut self, weights: &SymmetricInt8Weights) -> GraphValue {
        let (weight_name, weight_dimensions, data_value) = self.stage_int8_weight_blob(weights);
        let (scale_value, zero_point_value) = if weights.is_per_tensor_scale() {
            (
                fp16_tensor_value(weights.fp16_scales(), &[]),
                int8_tensor_value(&[0], &[]),
            )
        } else {
            let scale_dimensions = [weights.output_channels()];
            let scale_offset = self.weight_blob_file().append_fp16(weights.fp16_scales());
            let zero_points = vec![0_i8; weights.output_channels()];
            let zero_point_offset = self.weight_blob_file().append_int8(&zero_points);
            (
                weight_blob_value(MilDataType::Float16, &scale_dimensions, scale_offset),
                weight_blob_value(MilDataType::Int8, &scale_dimensions, zero_point_offset),
            )
        };
        let operation = MilOperation::new("constexpr_affine_dequantize", &weight_name)
            .attribute("quantized_data", &data_value)
            .attribute("scale", &scale_value)
            .attribute("zero_point", &zero_point_value)
            .attribute("axis", &int32_tensor_value(&[0], &[]));
        self.finish_fp16_weight_operation(weight_name, weight_dimensions, operation)
    }

    fn stage_int8_weight_blob(
        &mut self,
        weights: &SymmetricInt8Weights,
    ) -> (String, [usize; 4], Vec<u8>) {
        let weight_name = self.fresh_name();
        let weight_dimensions = [weights.output_channels(), weights.input_channels(), 1, 1];
        let data_offset = self
            .weight_blob_file()
            .append_int8(weights.quantized_values());
        let data_value = weight_blob_value(MilDataType::Int8, &weight_dimensions, data_offset);
        (weight_name, weight_dimensions, data_value)
    }

    fn finish_fp16_weight_operation(
        &mut self,
        weight_name: String,
        weight_dimensions: [usize; 4],
        operation: MilOperation,
    ) -> GraphValue {
        self.record_tensor_shape(&weight_dimensions);
        self.push_operation(
            operation
                .output(
                    &weight_name,
                    &tensor_value_type(MilDataType::Float16, &weight_dimensions),
                )
                .into_bytes(),
        );
        GraphValue::new(
            weight_name,
            MilDataType::Float16,
            weight_dimensions.to_vec(),
        )
    }

    /// Quantizes an fp16 activation tensor to signed `int8` using a positive
    /// scalar fp16 `scale` (`round(x / scale).clamp(-128, 127)`).
    pub fn quantize_fp16_to_int8(
        &mut self,
        input: &GraphValue,
        scale: f32,
    ) -> Result<GraphValue, MilGraphError> {
        validate_quantization_op("quantize", input, MilDataType::Float16, scale)?;
        let scale_value = self.fp16_scalar(scale);
        let dtype_constant = self.string_constant("int8");
        Ok(self.emit(
            "quantize",
            &[
                ("input", input.name()),
                ("scale", scale_value.name()),
                ("output_dtype", &dtype_constant),
            ],
            MilDataType::Int8,
            input.dimensions().to_vec(),
        ))
    }

    /// Dequantizes a signed `int8` activation tensor back to fp16 using a
    /// positive scalar fp16 `scale` (`scale * x`).
    pub fn dequantize_int8_to_fp16(
        &mut self,
        input: &GraphValue,
        scale: f32,
    ) -> Result<GraphValue, MilGraphError> {
        validate_quantization_op("dequantize", input, MilDataType::Int8, scale)?;
        let scale_value = self.fp16_scalar(scale);
        Ok(self.emit(
            "dequantize",
            &[("input", input.name()), ("scale", scale_value.name())],
            MilDataType::Float16,
            input.dimensions().to_vec(),
        ))
    }

    /// Rounds an fp16 activation tensor through `quantize(int8) -> dequantize(fp16)`
    /// with symmetric scale `scale`, enabling Core ML W8A8 lowering when paired
    /// with signed `int8` convolution weights.
    pub fn quantize_dequantize_int8(
        &mut self,
        input: &GraphValue,
        scale: f32,
    ) -> Result<GraphValue, MilGraphError> {
        let quantized = self.quantize_fp16_to_int8(input, scale)?;
        self.dequantize_int8_to_fp16(&quantized, scale)
    }
}

fn validate_weight_dimensions(
    actual_weight_count: usize,
    output_channels: usize,
    input_channels: usize,
) -> Result<(), SymmetricInt8WeightError> {
    if output_channels == 0 || input_channels == 0 {
        return Err(SymmetricInt8WeightError::ZeroDimension {
            output_channels,
            input_channels,
        });
    }
    let expected = output_channels.saturating_mul(input_channels);
    if actual_weight_count != expected {
        return Err(SymmetricInt8WeightError::WeightCountMismatch {
            output_channels,
            input_channels,
            expected,
            actual: actual_weight_count,
        });
    }
    Ok(())
}

fn validate_quantization_op(
    operation: &'static str,
    input: &GraphValue,
    expected_type: MilDataType,
    scale: f32,
) -> Result<(), MilGraphError> {
    if input.data_type() != expected_type {
        return Err(MilGraphError::QuantizationTypeMismatch {
            operation,
            expected: expected_type,
            actual: input.data_type(),
        });
    }
    if !scale.is_finite() || scale <= 0.0 || f16_bits_to_f32(f32_to_f16_bits(scale)) <= 0.0 {
        return Err(MilGraphError::InvalidQuantizationScale {
            operation,
            scale_bits: scale.to_bits(),
        });
    }
    Ok(())
}

fn symmetric_fp16_scale(values: &[f32]) -> u16 {
    let floor_scale = f16_bits_to_f32(SMALLEST_NORMAL_FP16_BITS);
    let max_abs = values
        .iter()
        .fold(0.0_f32, |peak, weight| peak.max(weight.abs()));
    f32_to_f16_bits((max_abs / SYMMETRIC_INT8_MAX_MAGNITUDE).max(floor_scale))
}

fn quantize_symmetric_i8(weight: f32, decoded_scale: f32) -> i8 {
    (weight / decoded_scale)
        .round()
        .clamp(-SYMMETRIC_INT8_MAX_MAGNITUDE, SYMMETRIC_INT8_MAX_MAGNITUDE) as i8
}

#[cfg(test)]
#[path = "mil_graph_quantization_tests.rs"]
mod tests;
