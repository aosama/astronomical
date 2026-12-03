//! The rotary position embedding of a full-attention layer, as MLX applies it
//! to Qwen 3.5: in every head, dimension `i` of the first `R/2` pairs with
//! dimension `i + R/2`, and the pair turns by `position · base^(−2i/R)`.
//! Dimensions past `R` pass through.
//!
//! The cosines and sines are program inputs, not constants, so one program
//! serves every position: the caller fills them for the tokens it hands in.
//! That is a table of `R/2` numbers a token, which the CPU computes in f64.

use super::layer_error::DecoderLayerError;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;

const HEAD_DIMENSION_AXIS: usize = 2;

/// `[pairs][tokens]` cosines and sines of the angles each pair turns by.
#[derive(Clone, Debug, PartialEq)]
pub struct RotaryTables {
    pub cosines: Vec<f32>,
    pub sines: Vec<f32>,
}

/// The tables for `token_count` tokens starting at `first_position`.
#[must_use]
pub fn rotary_tables(
    first_position: usize,
    token_count: usize,
    pair_count: usize,
    base: f32,
) -> RotaryTables {
    let mut cosines = Vec::with_capacity(pair_count * token_count);
    let mut sines = Vec::with_capacity(pair_count * token_count);
    for pair_index in 0..pair_count {
        let inverse_frequency = f64::from(base).powf(-(pair_index as f64) / pair_count as f64);
        for token_index in 0..token_count {
            let angle = (first_position + token_index) as f64 * inverse_frequency;
            cosines.push(angle.cos() as f32);
            sines.push(angle.sin() as f32);
        }
    }
    RotaryTables { cosines, sines }
}

/// Turns `[1, heads, head_dimension, tokens]` by `[1, pairs, 1, tokens]`
/// cosines and sines.
pub fn rotary_applied(
    graph: &mut MilGraph,
    heads: &GraphValue,
    cosines: &GraphValue,
    sines: &GraphValue,
) -> Result<GraphValue, DecoderLayerError> {
    let head_dimension = heads.dimensions()[HEAD_DIMENSION_AXIS];
    let pair_count = cosines.dimensions()[1];
    let token_count = cosines.dimensions()[3];
    if 2 * pair_count > head_dimension {
        return Err(DecoderLayerError::RotaryDimensionsOutsideHead {
            rotary_dimension: 2 * pair_count,
            head_dimension,
        });
    }
    let first_halves = graph.slice_axis(heads, HEAD_DIMENSION_AXIS, 0, pair_count)?;
    let second_halves = graph.slice_axis(heads, HEAD_DIMENSION_AXIS, pair_count, pair_count)?;
    let pair_cosines = graph.reshape(cosines, &[1, 1, pair_count, token_count])?;
    let pair_sines = graph.reshape(sines, &[1, 1, pair_count, token_count])?;
    let (turned_first, turned_second) = turned_pairs(
        graph,
        (&first_halves, &second_halves),
        (&pair_cosines, &pair_sines),
    )?;
    if 2 * pair_count == head_dimension {
        return Ok(graph.concat(&[&turned_first, &turned_second], HEAD_DIMENSION_AXIS)?);
    }
    let unturned = graph.slice_axis(
        heads,
        HEAD_DIMENSION_AXIS,
        2 * pair_count,
        head_dimension - 2 * pair_count,
    )?;
    Ok(graph.concat(
        &[&turned_first, &turned_second, &unturned],
        HEAD_DIMENSION_AXIS,
    )?)
}

/// `(a cos − b sin, a sin + b cos)` for each pair `(a, b)`.
fn turned_pairs(
    graph: &mut MilGraph,
    (first_halves, second_halves): (&GraphValue, &GraphValue),
    (cosines, sines): (&GraphValue, &GraphValue),
) -> Result<(GraphValue, GraphValue), DecoderLayerError> {
    let first_by_cosine = graph.binary(BinaryOperation::Multiply, first_halves, cosines)?;
    let second_by_sine = graph.binary(BinaryOperation::Multiply, second_halves, sines)?;
    let first_by_sine = graph.binary(BinaryOperation::Multiply, first_halves, sines)?;
    let second_by_cosine = graph.binary(BinaryOperation::Multiply, second_halves, cosines)?;
    Ok((
        graph.binary(BinaryOperation::Subtract, &first_by_cosine, &second_by_sine)?,
        graph.binary(BinaryOperation::Add, &first_by_sine, &second_by_cosine)?,
    ))
}

#[cfg(test)]
#[path = "rotary_position_tests.rs"]
mod tests;
