use super::{DEFAULT_LUT_ROWS_PER_TABLE, effective_rows_per_table, quantize_output_grouped_lut};
use crate::documents::mil_graph_compression::SubByteLutBits;
use crate::weights::half_precision::f16_bits_to_f32;

#[test]
fn should_resolve_largest_clean_divisor_for_rows_per_table() {
    assert_eq!(effective_rows_per_table(1_152, 32), 32);
    assert_eq!(effective_rows_per_table(3_456, 32), 32);
    assert_eq!(effective_rows_per_table(4_352, 32), 32);
    assert_eq!(effective_rows_per_table(4_608, 32), 32);
    assert_eq!(effective_rows_per_table(2_048, 32), 32);
    assert_eq!(effective_rows_per_table(12, 32), 12);
    assert_eq!(effective_rows_per_table(10, 8), 5);
    assert_eq!(effective_rows_per_table(17, 32), 17);
    assert_eq!(effective_rows_per_table(17, 8), 1);
    assert_eq!(effective_rows_per_table(0, 32), 0);
}

#[test]
fn should_reject_invalid_lut_weight_lengths() {
    assert!(quantize_output_grouped_lut(&[0.0; 10], 4, 4, SubByteLutBits::Bits4, 4).is_err());
    assert!(quantize_output_grouped_lut(&[], 0, 4, SubByteLutBits::Bits4, 4).is_err());
}

#[test]
fn should_quantize_gaussian_like_weights_to_4bit_lut_with_high_cosine() {
    let out_ch = 64_usize;
    let in_ch = 256_usize;
    let mut weights = Vec::with_capacity(out_ch * in_ch);
    let mut state = 0x1234_5678_9abc_def0_u64;
    for _ in 0..(out_ch * in_ch) {
        // Sum of 6 uniforms approximates a zero-mean Gaussian with realistic tails.
        let mut sum = 0.0_f32;
        for _ in 0..6 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let unit = ((state >> 40) as f32) / ((1_u32 << 24) as f32);
            sum += unit - 0.5;
        }
        weights.push(sum * 0.08);
    }
    // Inject a few heavy outliers that would degrade uniform min-max quantization.
    weights[0] = 0.95;
    weights[in_ch * 32 + 7] = -0.88;

    let quantized = quantize_output_grouped_lut(
        &weights,
        out_ch,
        in_ch,
        SubByteLutBits::Bits4,
        DEFAULT_LUT_ROWS_PER_TABLE,
    )
    .expect("quantize 4-bit LUT");
    assert_eq!(quantized.group_count, 2);
    assert_eq!(quantized.rows_per_table, 32);
    assert_eq!(quantized.indices.len(), out_ch * in_ch);
    assert_eq!(quantized.lut_fp16.len(), 2 * 16);

    let mut dot = 0.0_f64;
    let mut norm_ref = 0.0_f64;
    let mut norm_deq = 0.0_f64;
    for (index, &reference) in weights.iter().enumerate() {
        let group = index / (32 * in_ch);
        let code = quantized.indices[index] as usize;
        assert!(code < 16);
        let deq = f16_bits_to_f32(quantized.lut_fp16[group * 16 + code]);
        dot += f64::from(reference) * f64::from(deq);
        norm_ref += f64::from(reference) * f64::from(reference);
        norm_deq += f64::from(deq) * f64::from(deq);
    }
    let cosine = dot / (norm_ref.sqrt() * norm_deq.sqrt());
    assert!(
        cosine >= 0.994,
        "expected Lloyd-Max 4-bit LUT cosine >= 0.994 even with outliers, got {cosine:.6}"
    );
}
