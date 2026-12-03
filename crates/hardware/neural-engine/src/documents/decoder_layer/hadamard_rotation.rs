//! The Prism rotation a ternary checkpoint applies to every projection's input:
//! multiply by the checkpoint's ±1 signs, then a normalized Walsh-Hadamard
//! transform on each block of channels.
//!
//! A prompt block writes that as one batched matmul: block `g`'s matrix is
//! `H · diag(s_g)` with `H` holding exactly ±1, so negating a column applies
//! its sign, and `1/√B` follows as one scale. ±1 rather than `±1/√512`
//! because `1/√512` is not an fp16 value, while ±1 is exact, and because a
//! product with a weight that small can fall below fp16's smallest normal
//! value, where the Neural Engine drops it. Measured alone on Bonsai 2B's
//! real values, over 2,048 and 6,144 channels, the matmul is within `3.2e-4`
//! of exact fp32: fp16 rounding and no more (issue #2900, rung 3).
//!
//! One token writes the same transform as the fast Walsh–Hadamard butterfly.
//! The matmul's `block × block` matrix costs more than the arithmetic at that
//! width, and inside a whole DeltaNet layer the butterfly was the faster one
//! while a 512-token block still preferred the matmul.

use super::layer_error::DecoderLayerError;
use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;

const FP16_SIGN_BIT: u16 = 0x8000;
const FP16_ONE: u16 = 0x3c00;
const CHANNEL_AXIS: usize = 1;

/// `H_blocks · (signs ⊙ x)` over the channels of a `[1, channels, 1, width]` value.
pub fn hadamard_rotated(
    graph: &mut MilGraph,
    x: &GraphValue,
    signs: &[f32],
    block_size: usize,
) -> Result<GraphValue, DecoderLayerError> {
    if graph.rotates_in_stages(x.dimensions()[3]) {
        return hadamard_rotated_in_stages(graph, x, signs, block_size);
    }
    hadamard_rotated_by_matmul(graph, x, signs, block_size)
}

/// The rotation as one batched matmul of a ±1 matrix. Faster at a prompt
/// block's width; a one-token reply uses [`hadamard_rotated_in_stages`].
pub fn hadamard_rotated_by_matmul(
    graph: &mut MilGraph,
    x: &GraphValue,
    signs: &[f32],
    block_size: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let channel_count = x.dimensions()[CHANNEL_AXIS];
    if signs.len() != channel_count {
        return Err(DecoderLayerError::WeightLength {
            weight_name: "rotation signs",
            expected: channel_count,
            actual: signs.len(),
        });
    }
    if block_size == 0 || !channel_count.is_multiple_of(block_size) {
        return Err(DecoderLayerError::UnevenRotationBlocks {
            channel_count,
            block_size,
        });
    }
    let block_count = channel_count / block_size;
    let token_count = x.dimensions()[3];
    let signed_blocks = signed_hadamard_blocks(signs, block_size)?;
    let rotation_weight =
        graph.fp16_constant(&[block_count, block_size, block_size], &signed_blocks)?;
    let blocks = graph.reshape(x, &[block_count, block_size, token_count])?;
    let rotated_blocks = graph.matmul(&rotation_weight, &blocks, false, false)?;
    let rotated = graph.reshape(&rotated_blocks, &[1, channel_count, 1, token_count])?;
    Ok(graph.scale(&rotated, 1.0 / (block_size as f32).sqrt())?)
}

/// The same rotation as [`hadamard_rotated`], by the fast Walsh–Hadamard
/// butterfly. The matmul reads a `block × block` matrix of ±1 for a transform
/// whose only arithmetic is addition and subtraction; this reads no weight,
/// and Sylvester order is the same `(−1)^popcount(row & column)`.
pub fn hadamard_rotated_in_stages(
    graph: &mut MilGraph,
    x: &GraphValue,
    signs: &[f32],
    block_size: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let channel_count = x.dimensions()[CHANNEL_AXIS];
    check_rotation(channel_count, signs, block_size)?;
    let token_count = x.dimensions()[3];
    let block_count = channel_count / block_size;
    let signed = signed_channels(graph, x, signs)?;
    let mut blocks = graph.reshape(&signed, &[block_count, block_size, token_count])?;
    let mut span = 1;
    while span < block_size {
        blocks = butterfly_span(graph, &blocks, span)?;
        span *= 2;
    }
    let rotated = graph.reshape(&blocks, &[1, channel_count, 1, token_count])?;
    Ok(graph.scale(&rotated, 1.0 / (block_size as f32).sqrt())?)
}

fn check_rotation(
    channel_count: usize,
    signs: &[f32],
    block_size: usize,
) -> Result<(), DecoderLayerError> {
    if signs.len() != channel_count {
        return Err(DecoderLayerError::WeightLength {
            weight_name: "rotation signs",
            expected: channel_count,
            actual: signs.len(),
        });
    }
    if block_size == 0 || !channel_count.is_multiple_of(block_size) {
        return Err(DecoderLayerError::UnevenRotationBlocks {
            channel_count,
            block_size,
        });
    }
    if !block_size.is_power_of_two() {
        return Err(DecoderLayerError::RotationBlockNotPowerOfTwo { block_size });
    }
    Ok(())
}

/// One butterfly pass: pairs `span` apart become their sum and difference.
fn butterfly_span(
    graph: &mut MilGraph,
    blocks: &GraphValue,
    span: usize,
) -> Result<GraphValue, DecoderLayerError> {
    let block_count = blocks.dimensions()[0];
    let block_size = blocks.dimensions()[1];
    let token_count = blocks.dimensions()[2];
    let pair_count = block_size / (2 * span);
    let paired = graph.reshape(blocks, &[block_count, pair_count, 2, span, token_count])?;
    let even_half = graph.slice_axis(&paired, 2, 0, 1)?;
    let odd_half = graph.slice_axis(&paired, 2, 1, 1)?;
    let summed = graph.binary(BinaryOperation::Add, &even_half, &odd_half)?;
    let difference = graph.binary(BinaryOperation::Subtract, &even_half, &odd_half)?;
    let combined = graph.concat(&[&summed, &difference], 2)?;
    Ok(graph.reshape(&combined, &[block_count, block_size, token_count])?)
}

fn signed_channels(
    graph: &mut MilGraph,
    x: &GraphValue,
    signs: &[f32],
) -> Result<GraphValue, DecoderLayerError> {
    let sign_bits = unit_sign_bits(signs)?;
    let sign_vector = graph.fp16_constant(&[1, signs.len(), 1, 1], &sign_bits)?;
    Ok(graph.binary(BinaryOperation::Multiply, x, &sign_vector)?)
}

fn unit_sign_bits(signs: &[f32]) -> Result<Vec<u16>, DecoderLayerError> {
    let mut sign_bits = Vec::with_capacity(signs.len());
    for (sign_index, sign) in signs.iter().enumerate() {
        if *sign == 1.0 {
            sign_bits.push(FP16_ONE);
        } else if *sign == -1.0 {
            sign_bits.push(FP16_ONE | FP16_SIGN_BIT);
        } else {
            return Err(DecoderLayerError::RotationSignNotUnit {
                sign_index,
                sign: *sign,
            });
        }
    }
    Ok(sign_bits)
}

/// Row `g · B + r`, column `c` holds `H[r][c] · signs[g · B + c]` as fp16,
/// where `H[r][c] = (−1)^popcount(r & c)`: the Sylvester-ordered Walsh-Hadamard
/// matrix before its `1/√B`.
fn signed_hadamard_blocks(signs: &[f32], block_size: usize) -> Result<Vec<u16>, DecoderLayerError> {
    let hadamard = unit_hadamard_fp16(block_size);
    let mut signed_blocks = Vec::with_capacity(signs.len() * block_size);
    for (block_index, block_signs) in signs.chunks_exact(block_size).enumerate() {
        let negated_columns = negated_column_bits(block_signs, block_index * block_size)?;
        for hadamard_row in hadamard.chunks_exact(block_size) {
            for (entry_bits, negation_bit) in hadamard_row.iter().zip(&negated_columns) {
                signed_blocks.push(entry_bits ^ negation_bit);
            }
        }
    }
    Ok(signed_blocks)
}

fn unit_hadamard_fp16(block_size: usize) -> Vec<u16> {
    let mut matrix = Vec::with_capacity(block_size * block_size);
    for row_index in 0..block_size {
        for column_index in 0..block_size {
            let is_negative = (row_index & column_index).count_ones() % 2 == 1;
            matrix.push(if is_negative {
                FP16_ONE | FP16_SIGN_BIT
            } else {
                FP16_ONE
            });
        }
    }
    matrix
}

/// The fp16 sign bit to flip for each column, refusing anything but ±1.
fn negated_column_bits(
    block_signs: &[f32],
    first_sign_index: usize,
) -> Result<Vec<u16>, DecoderLayerError> {
    let mut negation_bits = Vec::with_capacity(block_signs.len());
    for (offset, sign) in block_signs.iter().enumerate() {
        let negation_bit = if *sign == 1.0 {
            0
        } else if *sign == -1.0 {
            FP16_SIGN_BIT
        } else {
            return Err(DecoderLayerError::RotationSignNotUnit {
                sign_index: first_sign_index + offset,
                sign: *sign,
            });
        };
        negation_bits.push(negation_bit);
    }
    Ok(negation_bits)
}

#[cfg(test)]
#[path = "hadamard_rotation_tests.rs"]
mod tests;
