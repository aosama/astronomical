use super::factor_and_normalize_fp16_weights;
use crate::documents::model_interface::ModelDocumentError;
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};
use crate::weights::shared_lookup_tables::{LookupTableBits, SharedLookupTables};

#[test]
fn should_recover_rank_one_block_scaled_ternary_weights_accurately_with_uint2() {
    let output_channels = 8;
    let input_channels = 256;
    let block_columns = 128;
    let row_scales = [0.008_f32, 0.015, 0.025, 0.045, 0.011, 0.033, 0.019, 0.060];
    let block_scales = [0.65_f32, 1.55];

    let mut original_fp16 = Vec::with_capacity(output_channels * input_channels);
    for (row_index, &r_scale) in row_scales.iter().enumerate() {
        for col_index in 0..input_channels {
            let b_scale = block_scales[col_index / block_columns];
            let ternary = match (row_index * 7 + col_index * 3) % 4 {
                0 => 1.0_f32,
                1 => -1.0_f32,
                _ => 0.0_f32,
            };
            original_fp16.push(f32_to_f16_bits(r_scale * b_scale * ternary));
        }
    }

    let unfactored = SharedLookupTables::from_fp16_weights_with_bits(
        &original_fp16,
        output_channels,
        input_channels,
        output_channels,
        LookupTableBits::Bits2,
    )
    .expect("plain uint2 encodes");
    let factored = SharedLookupTables::from_fp16_weights_with_factored_scales(
        &original_fp16,
        output_channels,
        input_channels,
        output_channels,
        block_columns,
        LookupTableBits::Bits2,
    )
    .expect("factored uint2 encodes");

    let unfactored_rms = rms_error(&original_fp16, &unfactored.reconstructed_fp16());
    let factored_rms = rms_error(&original_fp16, &factored.reconstructed_fp16());

    assert!(
        factored_rms < 1.0e-4,
        "expected near-exact rank-1 uint2 recovery, got factored_rms={factored_rms}"
    );
    assert!(
        factored_rms * 20.0 < unfactored_rms,
        "expected factored uint2 ({factored_rms}) to beat plain uint2 ({unfactored_rms}) by >20x"
    );
}

#[test]
fn should_preserve_exact_zeros_and_handle_all_zero_rows_and_blocks() {
    let mut fp16_weights = vec![0_u16; 4 * 8];
    // Row 1 has nonzero weights only in block 0; row 0 and block 1 are all zero.
    fp16_weights[8] = f32_to_f16_bits(0.02);
    fp16_weights[10] = f32_to_f16_bits(-0.02);

    let factored = SharedLookupTables::from_fp16_weights_with_factored_scales(
        &fp16_weights,
        4,
        8,
        4,
        4,
        LookupTableBits::Bits2,
    )
    .expect("handles all-zero rows and blocks");
    let reconstructed = factored.reconstructed_fp16();

    for (index, (&expected_bits, &actual_bits)) in
        fp16_weights.iter().zip(&reconstructed).enumerate()
    {
        let expected = f16_bits_to_f32(expected_bits);
        let actual = f16_bits_to_f32(actual_bits);
        if expected == 0.0 {
            assert_eq!(actual, 0.0, "zero weight at {index} became {actual}");
        } else {
            assert!((expected - actual).abs() < 1.0e-4);
        }
    }
}

#[test]
fn should_reject_empty_or_mismatched_shapes_in_scale_factorization() {
    assert!(matches!(
        factor_and_normalize_fp16_weights(&[0; 5], 2, 4, 2),
        Err(ModelDocumentError::WeightCountMismatch { .. })
    ));
    assert!(matches!(
        factor_and_normalize_fp16_weights(&[], 0, 4, 2),
        Err(ModelDocumentError::WeightCountMismatch { .. })
    ));
    assert!(matches!(
        factor_and_normalize_fp16_weights(&[0; 8], 2, 4, 0),
        Err(ModelDocumentError::WeightCountMismatch { .. })
    ));
}

fn rms_error(reference_fp16: &[u16], candidate_fp16: &[u16]) -> f64 {
    let sum_sq: f64 = reference_fp16
        .iter()
        .zip(candidate_fp16)
        .map(|(&left, &right)| {
            let diff = f64::from(f16_bits_to_f32(left)) - f64::from(f16_bits_to_f32(right));
            diff * diff
        })
        .sum();
    (sum_sq / reference_fp16.len() as f64).sqrt()
}
