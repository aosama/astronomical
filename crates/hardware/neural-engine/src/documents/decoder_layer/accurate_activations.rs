//! SiLU, sigmoid and softplus written from operations the Neural Engine
//! computes accurately, because its own three are approximations (issue
//! #2900, rung 3).
//!
//! Measured alone on Bonsai 2B layer 0's real pre-activations, against exact
//! fp32, as each vector's error relative to its own length:
//!
//! ```text
//! silu operation                 4.6e-2     x / (1 + exp(−x))            4.4e-4
//! x · sigmoid(x)                 4.6e-2     x · (½ + ½ tanh(x/2))        8.9e-4
//! sigmoid operation              1.7e-3     ½ + ½ tanh(x/2)              5.0e-4
//! ```
//!
//! `x · sigmoid(x)` is no way out: Core ML fuses it back into `silu`. A 4.6 %
//! error in every MLP gate, and in the queries and keys before their per-head
//! normalization, put a whole layer at cosine 0.986. The Neural Engine's
//! `softplus` is far off for large inputs (errors up to 6.6 at `x ≈ 10`), so
//! it is only ever evaluated at `x ≤ 0`.

use crate::documents::mil_graph::{GraphValue, MilGraph, MilGraphError};
use crate::documents::mil_graph_operations::{BinaryOperation, UnaryOperation};

/// `exp` is only taken of values up to this: `e¹¹ ≈ 59,874` is the last whole
/// power of `e` below fp16's largest value, 65,504. Past it the sigmoid is
/// below `1.7e-5` and is held there, so SiLU of a very negative `x` comes out
/// as `x · 1.7e-5` instead of nearly zero: an absolute error under `1.1e-3`
/// down to `x = −64`.
pub(crate) const LARGEST_EXPONENT: f32 = 11.0;

/// `x · σ(x)` as `x / (1 + exp(−x))`.
pub fn accurate_silu(graph: &mut MilGraph, x: &GraphValue) -> Result<GraphValue, MilGraphError> {
    let denominator = one_plus_exponential_of_negated(graph, x)?;
    graph.binary(BinaryOperation::Divide, x, &denominator)
}

/// `σ(x)` as `1 / (1 + exp(−x))`.
pub fn accurate_sigmoid(graph: &mut MilGraph, x: &GraphValue) -> Result<GraphValue, MilGraphError> {
    let denominator = one_plus_exponential_of_negated(graph, x)?;
    let one = graph.fp16_scalar(1.0);
    graph.binary(BinaryOperation::Divide, &one, &denominator)
}

/// `softplus(x) = relu(x) + softplus(−|x|)`, which evaluates the Neural
/// Engine's `softplus` only where its value lies in `(0, ln 2]`.
pub fn accurate_softplus(
    graph: &mut MilGraph,
    x: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    let positive_part = graph.unary(UnaryOperation::Relu, x)?;
    let magnitude = graph.unary(UnaryOperation::Abs, x)?;
    let negative_magnitude = graph.scale(&magnitude, -1.0)?;
    let bounded_softplus = graph.unary(UnaryOperation::Softplus, &negative_magnitude)?;
    graph.binary(BinaryOperation::Add, &positive_part, &bounded_softplus)
}

/// `1 + exp(min(−x, LARGEST_EXPONENT))`, never above fp16's range.
fn one_plus_exponential_of_negated(
    graph: &mut MilGraph,
    x: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    let negated = graph.scale(x, -1.0)?;
    let largest_exponent = graph.fp16_scalar(LARGEST_EXPONENT);
    let bounded = graph.binary(BinaryOperation::Minimum, &negated, &largest_exponent)?;
    let exponential = graph.unary(UnaryOperation::Exp, &bounded)?;
    let one = graph.fp16_scalar(1.0);
    graph.binary(BinaryOperation::Add, &exponential, &one)
}

#[cfg(test)]
#[path = "accurate_activations_tests.rs"]
mod tests;
