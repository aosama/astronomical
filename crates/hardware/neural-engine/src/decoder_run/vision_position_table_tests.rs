use tempfile::tempdir;

use super::{VisionPositionTable, VisionPositionTableError, write_vision_rotary_tables_fp16};
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

#[test]
fn should_round_trip_vision_position_table_through_disk() {
    let grid_side = 2_usize;
    let hidden_channels = 4_usize;
    let mut values = Vec::with_capacity(grid_side * grid_side * hidden_channels);
    for entry_index in 0..(grid_side * grid_side * hidden_channels) {
        values.push(f32_to_f16_bits((entry_index as f32) * 0.25 - 1.5));
    }
    let table = VisionPositionTable::new(grid_side, hidden_channels, values).expect("valid table");
    let temp = tempdir().expect("tempdir");
    let path = temp.path().join("vision_pos_embed.bin");
    table.write_to_file(&path).expect("write");

    let reloaded = VisionPositionTable::read_from_file(&path).expect("read");
    assert_eq!(reloaded, table);
}

#[test]
fn should_interpolate_corners_and_zero_pad_unused_bucket_columns() {
    // 2x2 table with channel 0 = row, channel 1 = col.
    let raw = vec![
        f32_to_f16_bits(0.0),
        f32_to_f16_bits(0.0),
        f32_to_f16_bits(0.0),
        f32_to_f16_bits(1.0),
        f32_to_f16_bits(1.0),
        f32_to_f16_bits(0.0),
        f32_to_f16_bits(1.0),
        f32_to_f16_bits(1.0),
    ];
    let table = VisionPositionTable::new(2, 2, raw).expect("table");
    let bucket_patches = 8_usize;
    let mut output = vec![0x3c00_u16; 2 * bucket_patches];
    table
        .interpolate_channel_major_fp16(2, 2, 2, bucket_patches, &mut output)
        .expect("interpolate");

    // 2x2 grid with merge_size=2 visits (0,0), (0,1), (1,0), (1,1).
    let expected_row = [0.0_f32, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let expected_col = [0.0_f32, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    for patch_index in 0..bucket_patches {
        assert!((f16_bits_to_f32(output[patch_index]) - expected_row[patch_index]).abs() < 1e-3);
        assert!(
            (f16_bits_to_f32(output[bucket_patches + patch_index]) - expected_col[patch_index])
                .abs()
                < 1e-3
        );
    }
}

#[test]
fn should_build_2d_vision_rotary_tables_with_identity_padding() {
    let head_dimension = 8_usize;
    let bucket_patches = 8_usize;
    let mut cosines = vec![0_u16; head_dimension * bucket_patches];
    let mut sines = vec![0_u16; head_dimension * bucket_patches];
    write_vision_rotary_tables_fp16(
        2,
        2,
        2,
        head_dimension,
        bucket_patches,
        &mut cosines,
        &mut sines,
    )
    .expect("rotary tables");

    // Patch 0 is at (0, 0): cos = 1, sin = 0 across all 8 channels.
    for channel in 0..head_dimension {
        assert!((f16_bits_to_f32(cosines[channel * bucket_patches]) - 1.0).abs() < 1e-3);
        assert!(f16_bits_to_f32(sines[channel * bucket_patches]).abs() < 1e-3);
    }
    // Patch 3 is at (1, 1): first half duplicates second half (rotate_half convention).
    let patch_three = 3_usize;
    for channel in 0..(head_dimension / 2) {
        assert_eq!(
            cosines[channel * bucket_patches + patch_three],
            cosines[(channel + head_dimension / 2) * bucket_patches + patch_three]
        );
        assert_eq!(
            sines[channel * bucket_patches + patch_three],
            sines[(channel + head_dimension / 2) * bucket_patches + patch_three]
        );
    }
    // Padded column 5 holds identity rotation (cos=1, sin=0).
    for channel in 0..head_dimension {
        assert!((f16_bits_to_f32(cosines[channel * bucket_patches + 5]) - 1.0).abs() < 1e-3);
        assert!(f16_bits_to_f32(sines[channel * bucket_patches + 5]).abs() < 1e-3);
    }
}

#[test]
fn should_reject_grid_larger_than_bucket() {
    let table = VisionPositionTable::new(2, 2, vec![0; 8]).expect("table");
    let mut output = vec![0_u16; 2 * 4];
    let outcome = table.interpolate_channel_major_fp16(4, 4, 2, 4, &mut output);
    assert!(matches!(
        outcome,
        Err(VisionPositionTableError::GridExceedsBucket {
            grid_height: 4,
            grid_width: 4,
            bucket_patch_count: 4
        })
    ));
}
