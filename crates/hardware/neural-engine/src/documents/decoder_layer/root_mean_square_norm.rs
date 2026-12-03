//! RMS normalization the Neural Engine computes in fp16 without losing small
//! vectors or overflowing large ones (issue #2900, rung 3).
//!
//! With `m = max |x|` along the normalized axis and `u = x / m`:
//!
//! ```text
//! x / √(mean(x²) + ε)  =  u / √(mean(u²) + (√ε / m)²)
//! ```
//!
//! Every square is then of a value in `[−1, 1]` whose largest is 1, so the
//! mean never overflows (a residual value of 256 would square to fp16's
//! limit) and never falls where the Neural Engine drops it (it drops any
//! product below fp16's smallest normal value). The model's `ε` is carried
//! exactly as `(√ε / m)²`, which matters: a Gated DeltaNet head whose output
//! is tiny has `mean(x²)` near `ε`, and `ε` is what keeps it small.
//!
//! Measured alone on Bonsai 2B layer 0's real values, this form is within
//! `7.6e-4` of exact fp32 over the residual stream and `5.6e-4` per head.
//! Simpler forms (`layer_norm` over `[x, −x]`, `reduce_mean`) were tried
//! while the layer's SiLU was still the Neural Engine's own inexact one, so
//! their poor whole-layer results then say nothing about them; they have not
//! been measured alone.

use super::layer_error::{DecoderLayerError, expect_length};
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::{BinaryOperation, Reduction, UnaryOperation};
use crate::weights::half_precision::f32_slice_to_f16_bits;

const SMALLEST_NORMAL_FP16: f32 = 6.103_515_6e-5;

/// `x / √(mean over axis of x² + ε)`, as the module describes.
pub fn root_mean_square_normalized(
    graph: &mut MilGraph,
    x: &GraphValue,
    axis: usize,
    epsilon: f32,
) -> Result<GraphValue, DecoderLayerError> {
    let reduced_axes = [axis as i32];
    let magnitudes = graph.unary(UnaryOperation::Abs, x)?;
    let largest_magnitude = graph.reduce(Reduction::Max, &magnitudes, &reduced_axes)?;
    // An all-zero vector would divide by zero; fp16's smallest normal value
    // keeps it zero, and `(√ε / m)²` stays below about 300.
    let smallest_normal = graph.fp16_scalar(SMALLEST_NORMAL_FP16);
    let divisor = graph.binary(
        BinaryOperation::Maximum,
        &largest_magnitude,
        &smallest_normal,
    )?;
    let unit_scaled = graph.binary(BinaryOperation::Divide, x, &divisor)?;
    let squares = graph.unary(UnaryOperation::Square, &unit_scaled)?;
    let mean_square = mean_along_axis(graph, &squares, axis)?;
    let root_epsilon = graph.fp16_scalar(epsilon.sqrt());
    let scaled_root_epsilon = graph.binary(BinaryOperation::Divide, &root_epsilon, &divisor)?;
    let scaled_epsilon = graph.unary(UnaryOperation::Square, &scaled_root_epsilon)?;
    let variance = graph.binary(BinaryOperation::Add, &mean_square, &scaled_epsilon)?;
    let root_mean_square = graph.unary(UnaryOperation::Sqrt, &variance)?;
    Ok(graph.binary(BinaryOperation::Divide, &unit_scaled, &root_mean_square)?)
}

/// The mean along `axis` as a matmul with a constant row of ones, the form
/// measured accurate over up to 2,048 squares (see the module).
fn mean_along_axis(
    graph: &mut MilGraph,
    x: &GraphValue,
    axis: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let dimensions = x.dimensions().to_vec();
    let leading: usize = dimensions[..axis].iter().product();
    let length = dimensions[axis];
    let trailing: usize = dimensions[axis + 1..].iter().product();
    let grouped = graph.reshape(x, &[leading, length, trailing])?;
    // Ones, then the division: weights of `1/length` would push each small
    // product below fp16's normal range, where the Neural Engine drops it.
    let summing_row =
        graph.fp16_constant(&[1, length], &f32_slice_to_f16_bits(&vec![1.0; length]))?;
    let summed = graph.matmul(&summing_row, &grouped, false, false)?;
    let averaged = graph.scale(&summed, 1.0 / length as f32)?;
    let mut reduced_dimensions = dimensions;
    reduced_dimensions[axis] = 1;
    Ok(graph.reshape(&averaged, &reduced_dimensions)?)
}

/// The normalization times a per-channel `gain` along `axis`.
pub fn weighted_root_mean_square_norm(
    graph: &mut MilGraph,
    x: &GraphValue,
    axis: usize,
    gain: &[f32],
    epsilon: f32,
) -> Result<GraphValue, DecoderLayerError> {
    expect_length("normalization gain", gain, x.dimensions()[axis])?;
    let normalized = root_mean_square_normalized(graph, x, axis, epsilon)?;
    let mut gain_dimensions = vec![1; x.dimensions().len()];
    gain_dimensions[axis] = gain.len();
    let gain_constant = graph.fp16_constant(&gain_dimensions, &f32_slice_to_f16_bits(gain))?;
    Ok(graph.binary(BinaryOperation::Multiply, &normalized, &gain_constant)?)
}

#[cfg(test)]
#[path = "root_mean_square_norm_tests.rs"]
mod tests;
