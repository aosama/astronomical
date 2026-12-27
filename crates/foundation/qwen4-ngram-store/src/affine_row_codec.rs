//! Bit-exact 4-bit affine row quantization and dequantization matching MLX (`dequantize_affine`).
//!
//! Qwen4's N-gram shards store each 128-wide head row in 4-bit affine format with
//! `group_size = 64`: 64 bytes of packed little-endian `u32` nibbles (`8` 4-bit
//! bins per `u32`), 4 bytes of BF16 scales (`2` groups), and 4 bytes of BF16
//! biases (`2` groups), totaling `72` bytes per head row (`1,152` bytes across 16 heads).

use ngram_database_contract::QuantizedHeadRowBytes;

/// Converts IEEE-754 BF16 raw 16-bit pattern to `f32`.
#[must_use]
pub const fn bf16_bits_to_f32(bf16_bits: u16) -> f32 {
    f32::from_bits((bf16_bits as u32) << 16)
}

/// Rounds `f32` to nearest-even BF16 16-bit pattern (matching MLX `bfloat16_t`).
#[must_use]
pub fn f32_to_bf16_bits(scalar_value: f32) -> u16 {
    if scalar_value.is_nan() {
        return 0x7FC0;
    }
    let raw_bits = scalar_value.to_bits();
    let least_significant_bit = (raw_bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32.wrapping_add(least_significant_bit);
    (raw_bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Dequantizes one 4-bit affine BF16 row into `f32` values (`bin * scale + bias`).
#[must_use]
pub fn dequantize_head_row_4bit(row_bytes: &QuantizedHeadRowBytes, group_size: usize) -> Vec<f32> {
    let group_count = row_bytes.scale_bytes.len() / 2;
    let mut output_values = Vec::with_capacity(group_count * group_size);
    let words_per_group = group_size / 8;
    for group_index in 0..group_count {
        let group_scale = read_bf16_at(&row_bytes.scale_bytes, group_index);
        let group_bias = read_bf16_at(&row_bytes.bias_bytes, group_index);
        for word_offset in 0..words_per_group {
            let byte_start = (group_index * words_per_group + word_offset) * 4;
            let packed_word = u32::from_le_bytes(
                row_bytes.packed_weight_bytes[byte_start..byte_start + 4]
                    .try_into()
                    .expect("4-byte u32 word"),
            );
            for nibble_position in 0..8 {
                let bin_value = ((packed_word >> (nibble_position * 4)) & 0x0F) as f32;
                output_values.push(bin_value * group_scale + group_bias);
            }
        }
    }
    output_values
}

/// Quantizes `row_values` (`f32`) into Qwen4's on-disk 4-bit affine BF16 format.
#[must_use]
pub fn quantize_head_row_4bit(row_values: &[f32], group_size: usize) -> QuantizedHeadRowBytes {
    assert!(
        group_size.is_multiple_of(8) && row_values.len().is_multiple_of(group_size),
        "row length must be a multiple of group_size (which must be a multiple of 8)"
    );
    let group_count = row_values.len() / group_size;
    let mut packed_weight_bytes = Vec::with_capacity(row_values.len() / 2);
    let mut scale_bytes = Vec::with_capacity(group_count * 2);
    let mut bias_bytes = Vec::with_capacity(group_count * 2);
    for group_values in row_values.chunks_exact(group_size) {
        let (scale_bf16, bias_bf16) = compute_mlx_affine_4bit_scale_and_bias(group_values);
        let scale_f32 = bf16_bits_to_f32(scale_bf16);
        let bias_f32 = bf16_bits_to_f32(bias_bf16);
        scale_bytes.extend_from_slice(&scale_bf16.to_le_bytes());
        bias_bytes.extend_from_slice(&bias_bf16.to_le_bytes());
        pack_group_nibbles(group_values, scale_f32, bias_f32, &mut packed_weight_bytes);
    }
    QuantizedHeadRowBytes {
        packed_weight_bytes,
        scale_bytes,
        bias_bytes,
    }
}

fn compute_mlx_affine_4bit_scale_and_bias(group_values: &[f32]) -> (u16, u16) {
    const NIBBLE_MAX_BIN: f32 = 15.0;
    const SCALE_EPSILON: f32 = 1e-7;
    let mut minimum_value = f32::INFINITY;
    let mut maximum_value = f32::NEG_INFINITY;
    for &element_value in group_values {
        minimum_value = minimum_value.min(element_value);
        maximum_value = maximum_value.max(element_value);
    }
    let bias_bf16 = f32_to_bf16_bits(minimum_value);
    let bias_f32 = bf16_bits_to_f32(bias_bf16);
    let raw_scale = ((maximum_value - bias_f32) / NIBBLE_MAX_BIN).max(SCALE_EPSILON);
    let scale_bf16 = f32_to_bf16_bits(raw_scale);
    (scale_bf16, bias_bf16)
}

fn pack_group_nibbles(
    group_values: &[f32],
    group_scale: f32,
    group_bias: f32,
    packed_destination: &mut Vec<u8>,
) {
    for eight_values in group_values.as_chunks::<8>().0 {
        let mut packed_word = 0_u32;
        for (nibble_position, &element_value) in eight_values.iter().enumerate() {
            let bf16_rounded = bf16_bits_to_f32(f32_to_bf16_bits(element_value));
            let bin_value = if group_scale == 0.0 {
                0.0
            } else {
                ((bf16_rounded - group_bias) / group_scale)
                    .round_ties_even()
                    .clamp(0.0, 15.0)
            };
            packed_word |= (bin_value as u32) << (nibble_position * 4);
        }
        packed_destination.extend_from_slice(&packed_word.to_le_bytes());
    }
}

fn read_bf16_at(raw_bytes: &[u8], element_index: usize) -> f32 {
    let byte_start = element_index * 2;
    let bf16_bits = u16::from_le_bytes([raw_bytes[byte_start], raw_bytes[byte_start + 1]]);
    bf16_bits_to_f32(bf16_bits)
}
