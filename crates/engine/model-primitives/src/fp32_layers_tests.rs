//! Contracts for the shared FP32 layers: each matches an f64 CPU oracle,
//! keeps the input dtype, and refuses a shape it cannot broadcast.

use mlx_bridge::MlxDtype;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use crate::synthetic_weights_test_support::{
    float32_values, initialize_test_runtime, largest_difference, upload_values,
    wide_shakespeare_values,
};

use super::{fp32_layer_norm, fp32_rms_norm, rotate_adjacent_pairs};

const ROW_COUNT: usize = 3;
const ROW_WIDTH: usize = 64;
const NORMALIZATION_EPSILON: f32 = 0.000_001;
const FLOAT32_TOLERANCE: f32 = 0.000_1;
const BATCH_SIZE: usize = 1;
const TOKEN_COUNT: usize = 3;
const HEAD_COUNT: usize = 2;
const FEATURE_WIDTH: usize = 8;
const ROTATION_TOLERANCE: f32 = 0.000_01;

fn layer_norm_oracle(row_values: &[f32]) -> Vec<f32> {
    let row_length = row_values.len() as f64;
    let mean = row_values
        .iter()
        .map(|value| f64::from(*value))
        .sum::<f64>()
        / row_length;
    let variance = row_values
        .iter()
        .map(|value| (f64::from(*value) - mean).powi(2))
        .sum::<f64>()
        / row_length;
    let inverse_deviation = 1.0 / (variance + f64::from(NORMALIZATION_EPSILON)).sqrt();
    row_values
        .iter()
        .map(|row_value| ((f64::from(*row_value) - mean) * inverse_deviation) as f32)
        .collect()
}

fn rms_norm_oracle(row_values: &[f32], scale_values: &[f32]) -> Vec<f32> {
    let row_length = row_values.len() as f64;
    let mean_square = row_values
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        / row_length;
    let inverse_root = 1.0 / (mean_square + f64::from(NORMALIZATION_EPSILON)).sqrt();
    row_values
        .iter()
        .zip(scale_values)
        .map(|(row_value, scale_value)| {
            (f64::from(*row_value) * inverse_root * f64::from(*scale_value)) as f32
        })
        .collect()
}

fn angle_tables(angles_per_pair: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut cosine_values = Vec::with_capacity(TOKEN_COUNT * FEATURE_WIDTH);
    let mut sine_values = Vec::with_capacity(TOKEN_COUNT * FEATURE_WIDTH);
    for pair_angle in angles_per_pair {
        for _ in 0..2 {
            cosine_values.push(pair_angle.cos());
            sine_values.push(pair_angle.sin());
        }
    }
    (cosine_values, sine_values)
}

fn rotation_oracle(head_values: &[f32], cosine_values: &[f32], sine_values: &[f32]) -> Vec<f32> {
    let mut rotated_values = vec![0.0_f32; head_values.len()];
    for token_index in 0..TOKEN_COUNT {
        for head_index in 0..HEAD_COUNT {
            let row_start = (token_index * HEAD_COUNT + head_index) * FEATURE_WIDTH;
            for pair_start in (0..FEATURE_WIDTH).step_by(2) {
                let table_index = token_index * FEATURE_WIDTH + pair_start;
                let cosine = f64::from(cosine_values[table_index]);
                let sine = f64::from(sine_values[table_index]);
                let real = f64::from(head_values[row_start + pair_start]);
                let imaginary = f64::from(head_values[row_start + pair_start + 1]);
                rotated_values[row_start + pair_start] = (real * cosine - imaginary * sine) as f32;
                rotated_values[row_start + pair_start + 1] =
                    (imaginary * cosine + real * sine) as f32;
            }
        }
    }
    rotated_values
}

fn assert_norm_oracles_dtypes_and_refusals(runtime: &MlxRuntime) {
    let input_values = wide_shakespeare_values(ROW_COUNT * ROW_WIDTH, 0);
    let scale_values = wide_shakespeare_values(ROW_WIDTH, 4096);
    let input = upload_values(
        runtime,
        &input_values,
        &[ROW_COUNT as i32, ROW_WIDTH as i32],
        MlxDtype::Float32,
    );
    let scale = upload_values(
        runtime,
        &scale_values,
        &[ROW_WIDTH as i32],
        MlxDtype::Float32,
    );

    let layer_normed = fp32_layer_norm(runtime, &input, NORMALIZATION_EPSILON).expect("layer norm");
    let expected_ln: Vec<f32> = input_values
        .chunks(ROW_WIDTH)
        .flat_map(layer_norm_oracle)
        .collect();
    assert!(
        largest_difference(&float32_values(runtime, &layer_normed), &expected_ln)
            < FLOAT32_TOLERANCE
    );

    let rms_normed =
        fp32_rms_norm(runtime, &input, &scale, NORMALIZATION_EPSILON).expect("rms norm");
    let expected_rms: Vec<f32> = input_values
        .chunks(ROW_WIDTH)
        .flat_map(|row| rms_norm_oracle(row, &scale_values))
        .collect();
    assert!(
        largest_difference(&float32_values(runtime, &rms_normed), &expected_rms)
            < FLOAT32_TOLERANCE
    );

    let bf16_input = upload_values(
        runtime,
        &wide_shakespeare_values(ROW_WIDTH, 1024),
        &[1, ROW_WIDTH as i32],
        MlxDtype::BFloat16,
    );
    let bf16_scale = upload_values(
        runtime,
        &scale_values,
        &[ROW_WIDTH as i32],
        MlxDtype::BFloat16,
    );
    assert_eq!(
        fp32_layer_norm(runtime, &bf16_input, NORMALIZATION_EPSILON)
            .unwrap()
            .dtype(),
        MlxDtype::BFloat16
    );
    assert_eq!(
        fp32_rms_norm(runtime, &bf16_input, &bf16_scale, NORMALIZATION_EPSILON)
            .unwrap()
            .dtype(),
        MlxDtype::BFloat16
    );

    let mismatched_scale = upload_values(
        runtime,
        &wide_shakespeare_values(ROW_WIDTH - 1, 0),
        &[ROW_WIDTH as i32 - 1],
        MlxDtype::Float32,
    );
    assert!(
        fp32_rms_norm(runtime, &input, &mismatched_scale, NORMALIZATION_EPSILON)
            .and_then(|scaled| scaled.to_vec_f32())
            .is_err()
    );
}

fn assert_rotation_oracle_zero_angle_and_refusals(runtime: &MlxRuntime) {
    let head_shape = [
        BATCH_SIZE as i32,
        TOKEN_COUNT as i32,
        HEAD_COUNT as i32,
        FEATURE_WIDTH as i32,
    ];
    let table_shape = [TOKEN_COUNT as i32, FEATURE_WIDTH as i32];
    let head_values = wide_shakespeare_values(TOKEN_COUNT * HEAD_COUNT * FEATURE_WIDTH, 0);
    let pair_angles = wide_shakespeare_values(TOKEN_COUNT * FEATURE_WIDTH / 2, 777);
    let (cos_vals, sin_vals) = angle_tables(&pair_angles);
    let rotated = rotate_adjacent_pairs(
        runtime,
        &upload_values(runtime, &head_values, &head_shape, MlxDtype::Float32),
        &upload_values(runtime, &cos_vals, &table_shape, MlxDtype::Float32),
        &upload_values(runtime, &sin_vals, &table_shape, MlxDtype::Float32),
    )
    .expect("rotation");
    assert!(
        largest_difference(
            &float32_values(runtime, &rotated),
            &rotation_oracle(&head_values, &cos_vals, &sin_vals)
        ) < ROTATION_TOLERANCE
    );

    let (zero_cos, zero_sin) = angle_tables(&[0.0; TOKEN_COUNT * FEATURE_WIDTH / 2]);
    let bf16_heads = upload_values(runtime, &head_values, &head_shape, MlxDtype::BFloat16);
    let zero_rotated = rotate_adjacent_pairs(
        runtime,
        &bf16_heads,
        &upload_values(runtime, &zero_cos, &table_shape, MlxDtype::Float32),
        &upload_values(runtime, &zero_sin, &table_shape, MlxDtype::Float32),
    )
    .expect("zero rotation");
    assert_eq!(zero_rotated.dtype(), MlxDtype::BFloat16);
    assert_eq!(
        float32_values(runtime, &zero_rotated),
        float32_values(runtime, &bf16_heads)
    );

    let short_table = upload_values(
        runtime,
        &wide_shakespeare_values((TOKEN_COUNT - 1) * FEATURE_WIDTH, 0),
        &[TOKEN_COUNT as i32 - 1, FEATURE_WIDTH as i32],
        MlxDtype::Float32,
    );
    assert!(
        rotate_adjacent_pairs(
            runtime,
            &upload_values(runtime, &head_values, &head_shape, MlxDtype::Float32),
            &short_table,
            &short_table,
        )
        .and_then(|bad| bad.to_vec_f32())
        .is_err()
    );
}

#[test]
#[file_serial]
fn should_match_fp32_norm_and_rotation_oracles_and_refuse_bad_broadcasts() {
    let runtime = initialize_test_runtime();
    assert_norm_oracles_dtypes_and_refusals(&runtime);
    assert_rotation_oracle_zero_angle_and_refusals(&runtime);
}
