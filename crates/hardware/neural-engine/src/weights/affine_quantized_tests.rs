use super::{AffineQuantizationError, AffineQuantizedWeights, QuantizationLayout};
use crate::weights::half_precision::{f16_bits_slice_to_f32, f16_bits_to_f32, f32_to_f16_bits};
use test_harness::deterministic_values::{
    PROJECTION_WEIGHT_STANDARD_DEVIATION, bell_shaped_values,
};

const CHECKPOINT: QuantizationLayout = QuantizationLayout::CHECKPOINT_INT4;

fn row_groups(code_bits: u8, block_input_columns: usize) -> QuantizationLayout {
    QuantizationLayout {
        code_bits,
        block_output_rows: 1,
        block_input_columns,
    }
}

fn quantized_bell_shaped_weights(
    output_channels: usize,
    input_channels: usize,
    layout: QuantizationLayout,
) -> AffineQuantizedWeights {
    let weights = bell_shaped_values(
        0x0161,
        output_channels * input_channels,
        PROJECTION_WEIGHT_STANDARD_DEVIATION,
    );
    AffineQuantizedWeights::quantize(&weights, output_channels, input_channels, layout)
        .expect("the layout is valid")
}

fn evenly_spaced_weights(code_count: u16) -> Vec<f32> {
    (0..code_count)
        .map(|code| -1.0 + 0.125 * f32::from(code))
        .collect()
}

#[test]
fn should_quantize_exact_grid_constant_and_bell_shaped_weights_within_half_step() {
    assert_eq!(row_groups(4, 64).maximum_code(), 15);
    assert_eq!(row_groups(4, 64).code_count(), 16);
    assert_eq!(row_groups(8, 64).maximum_code(), 255);
    assert_eq!(row_groups(8, 64).code_count(), 256);
    assert_eq!(row_groups(0, 64).maximum_code(), 0);
    assert_eq!(row_groups(9, 64).maximum_code(), 255);
    assert_eq!(row_groups(u8::MAX, 64).maximum_code(), 255);

    let grid_weights: Vec<f32> = (0..16_u8).map(f32::from).collect();
    let exact_grid = AffineQuantizedWeights::quantize(&grid_weights, 1, 16, row_groups(4, 16))
        .expect("valid layout");
    assert_eq!(exact_grid.codes(), (0..16).collect::<Vec<u8>>().as_slice());
    assert_eq!(
        f16_bits_slice_to_f32(&exact_grid.dequantized_fp16()),
        grid_weights
    );

    let constant_group =
        AffineQuantizedWeights::quantize(&[0.25; 64], 1, 64, CHECKPOINT).expect("valid layout");
    assert!(f16_bits_to_f32(constant_group.shift_scale_offsets_fp16()[0]).is_finite());
    assert_eq!(constant_group.codes(), &[0; 64]);
    assert_eq!(
        f16_bits_slice_to_f32(&constant_group.dequantized_fp16()),
        vec![0.25; 64]
    );

    let eight_bit = quantized_bell_shaped_weights(8, 256, row_groups(8, 64));
    assert_eq!(eight_bit.codes().iter().max(), Some(&255));

    let original = bell_shaped_values(0x0161, 4 * 128, PROJECTION_WEIGHT_STANDARD_DEVIATION);
    let four_bit =
        AffineQuantizedWeights::quantize(&original, 4, 128, CHECKPOINT).expect("valid layout");
    assert_eq!(four_bit.codes().iter().max(), Some(&15));
    assert_eq!(four_bit.fp16_scales().len(), 4 * 128 / 64);
    let dequantized = f16_bits_slice_to_f32(&four_bit.dequantized_fp16());
    for (weight_index, (original_weight, dequantized_weight)) in
        original.iter().zip(&dequantized).enumerate()
    {
        let scale = f16_bits_to_f32(four_bit.fp16_scales()[weight_index / 64]);
        assert!((original_weight - dequantized_weight).abs() <= 0.55 * scale);
    }
}

#[test]
fn should_match_lookup_table_and_shift_scale_reconstructions_across_block_layouts() {
    let two_row_block = QuantizationLayout {
        code_bits: 4,
        block_output_rows: 2,
        block_input_columns: 64,
    };
    let shared_block = quantized_bell_shaped_weights(4, 128, two_row_block);
    assert_eq!(shared_block.block_grid(), [2, 2]);
    assert_eq!(shared_block.fp16_scales().len(), 4);
    assert_eq!(shared_block.block_lookup_tables_fp16().len(), 4 * 16);

    let stepped_weights = evenly_spaced_weights(16);
    let stepped = AffineQuantizedWeights::quantize(&stepped_weights, 1, 16, row_groups(4, 16))
        .expect("valid layout");
    assert_eq!(
        f16_bits_slice_to_f32(&stepped.block_lookup_tables_fp16()),
        stepped_weights
    );
    assert_eq!(
        stepped.shift_scale_offsets_fp16(),
        vec![f32_to_f16_bits(8.0)]
    );

    for layout in [CHECKPOINT, row_groups(8, 128)] {
        let quantized = quantized_bell_shaped_weights(4, 256, layout);
        let lookup_tables = quantized.block_lookup_tables_fp16();
        let looked_up: Vec<u16> = quantized
            .codes()
            .iter()
            .enumerate()
            .map(|(weight_index, code)| {
                let block_index = weight_index / layout.block_input_columns;
                lookup_tables[block_index * layout.code_count() + usize::from(*code)]
            })
            .collect();
        assert_eq!(looked_up, quantized.dequantized_fp16());
    }

    let shift_scaled = quantized_bell_shaped_weights(16, 512, CHECKPOINT);
    let checkpoint_weights = f16_bits_slice_to_f32(&shift_scaled.dequantized_fp16());
    let core_ml_weights = f16_bits_slice_to_f32(&shift_scaled.shift_scale_dequantized_fp16());
    for (weight_index, (checkpoint_weight, core_ml_weight)) in
        checkpoint_weights.iter().zip(&core_ml_weights).enumerate()
    {
        let scale = f16_bits_to_f32(shift_scaled.fp16_scales()[weight_index / 64]);
        let allowed_deviation = scale / 64.0 + checkpoint_weight.abs() / 1024.0;
        assert!((checkpoint_weight - core_ml_weight).abs() <= allowed_deviation);
    }
}

#[test]
fn should_slice_contraction_parts_along_block_boundaries_and_panic_on_invalid_cuts() {
    let multi_row_layout = QuantizationLayout {
        code_bits: 8,
        block_output_rows: 2,
        block_input_columns: 64,
    };
    let multi_row = quantized_bell_shaped_weights(4, 128, multi_row_layout);
    let first_half = multi_row.contraction_part(0, 64);
    assert_eq!(first_half.block_grid(), [2, 1]);
    assert_eq!(
        first_half.fp16_scales(),
        &[multi_row.fp16_scales()[0], multi_row.fp16_scales()[2]]
    );

    let checkpoint = quantized_bell_shaped_weights(2, 256, CHECKPOINT);
    let second_half = checkpoint.contraction_part(128, 128);
    assert_eq!(second_half.input_channels(), 128);
    assert_eq!(second_half.output_channels(), 2);
    assert_eq!(&second_half.codes()[..128], &checkpoint.codes()[128..256]);
    assert_eq!(&second_half.codes()[128..], &checkpoint.codes()[384..512]);
    assert_eq!(
        second_half.fp16_scales(),
        &[
            checkpoint.fp16_scales()[2],
            checkpoint.fp16_scales()[3],
            checkpoint.fp16_scales()[6],
            checkpoint.fp16_scales()[7],
        ]
    );

    let single_row = quantized_bell_shaped_weights(1, 128, CHECKPOINT);
    for (invalid_start, invalid_columns) in [(32, 64), (64, 128)] {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            single_row.contraction_part(invalid_start, invalid_columns)
        }));
        assert!(caught.is_err());
    }
}

#[test]
fn should_reject_uneven_block_tilings_unsupported_code_widths_and_mismatched_weight_counts() {
    assert_eq!(
        AffineQuantizedWeights::quantize(&[0.0; 96], 1, 96, CHECKPOINT),
        Err(AffineQuantizationError::UnevenBlocks {
            output_channels: 1,
            input_channels: 96,
            layout: CHECKPOINT,
        })
    );
    assert!(
        AffineQuantizedWeights::quantize(
            &[0.0; 192],
            3,
            64,
            QuantizationLayout {
                code_bits: 4,
                block_output_rows: 2,
                block_input_columns: 64,
            },
        )
        .is_err()
    );
    assert!(AffineQuantizedWeights::quantize(&[0.0; 64], 1, 64, row_groups(4, 0)).is_err());
    assert!(AffineQuantizedWeights::quantize(&[0.0; 64], 1, 64, row_groups(3, 64)).is_err());
    assert!(AffineQuantizedWeights::quantize(&[0.0; 64], 1, 64, row_groups(0, 64)).is_err());
    assert_eq!(
        AffineQuantizedWeights::quantize(&[0.0; 63], 1, 64, CHECKPOINT),
        Err(AffineQuantizationError::WeightCountMismatch {
            output_channels: 1,
            input_channels: 64,
            actual: 63,
        })
    );
}
