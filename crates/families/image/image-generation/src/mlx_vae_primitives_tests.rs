use super::{ChannelLastConv2d, VaeEvaluationMode, VaePrimitiveError, dimension_as_i32};
#[cfg(feature = "direct-mlx")]
use mlx_bridge::{MlxArray, MlxDtype};
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
#[cfg(feature = "direct-mlx")]
use serial_test::file_serial;

#[test]
fn should_convert_valid_dimensions_and_reject_out_of_range_dimensions() {
    // Positive & boundary: 0 and i32::MAX convert cleanly.
    assert_eq!(dimension_as_i32(0, "zero dimension").unwrap(), 0);
    assert_eq!(
        dimension_as_i32(i32::MAX as usize, "max dimension").unwrap(),
        i32::MAX
    );

    // Negative: i32::MAX + 1 fails with a descriptive geometry error.
    let overflow_error = dimension_as_i32((i32::MAX as usize) + 1, "oversized channel")
        .expect_err("dimension exceeding i32::MAX must fail");
    match overflow_error {
        VaePrimitiveError::Geometry(reason) => {
            assert!(reason.contains("oversized channel"));
        }
        VaePrimitiveError::Mlx(error) => panic!("expected Geometry error, got MLX error: {error}"),
    }
}

#[cfg(feature = "direct-mlx")]
fn strip_test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(256 * 1024 * 1024, 32 * 1024 * 1024).expect("valid test limits"),
    )
    .expect("MLX runtime")
}

#[cfg(feature = "direct-mlx")]
fn synthetic_f32(runtime: &MlxRuntime, shape: &[i32], seed: usize, dtype: MlxDtype) -> MlxArray {
    let count = shape.iter().map(|&dim| dim as usize).product::<usize>();
    let values: Vec<f32> = (0..count)
        .map(|index| (((index * 29 + seed * 13) % 97) as f32 / 48.0) - 1.0)
        .collect();
    let tensor = runtime.array_from_f32(&values, shape).expect("tensor");
    if dtype == MlxDtype::Float32 {
        tensor
    } else {
        runtime.astype(&tensor, dtype).expect("cast")
    }
}

#[cfg(feature = "direct-mlx")]
fn assert_arrays_match(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
    tolerance: f32,
    label: &str,
) {
    assert_eq!(actual.shape(), expected.shape(), "{label}: shape mismatch");
    let got = runtime
        .astype(actual, MlxDtype::Float32)
        .expect("actual f32")
        .to_vec_f32()
        .expect("actual vec");
    let want = runtime
        .astype(expected, MlxDtype::Float32)
        .expect("expected f32")
        .to_vec_f32()
        .expect("expected vec");
    for (index, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= tolerance,
            "{label}[{index}]: got {g} vs {w} (tol {tolerance})"
        );
    }
}

#[cfg(feature = "direct-mlx")]
#[test]
#[file_serial]
fn should_match_full_frame_conv2d_and_upsample_across_halo_row_strips() {
    let runtime = strip_test_runtime();
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return;
    }

    // Positive & uneven-tail boundary cases across FP32 and BF16.
    for (dtype, tolerance) in [(MlxDtype::Float32, 1e-4), (MlxDtype::BFloat16, 2e-2)] {
        let weight = synthetic_f32(&runtime, &[16, 3, 3, 8], 3, dtype);
        let bias = synthetic_f32(&runtime, &[16], 7, dtype);
        let conv = ChannelLastConv2d::from_ohwi_tensors(weight, bias, "test_conv", 8, 16, 3, 1)
            .expect("conv");

        for (height, strip_rows) in [(17, 6), (12, 4), (5, 8)] {
            let input = synthetic_f32(&runtime, &[1, height, 11, 8], height as usize, dtype);
            let expected = conv
                .forward(&runtime, &input, VaeEvaluationMode::Lazy)
                .expect("full conv");
            let actual = conv
                .forward_consuming_with_strip_rows(&runtime, input, strip_rows)
                .expect("strip conv");
            assert_arrays_match(&runtime, &actual, &expected, tolerance, "strip_conv2d");
        }

        for (in_height, out_strip_rows) in [(9, 6), (8, 4), (3, 8)] {
            let input = synthetic_f32(&runtime, &[1, in_height, 7, 8], in_height as usize, dtype);
            let upsampled =
                super::nearest_2x_spatial_upsample(&runtime, &input, VaeEvaluationMode::Lazy)
                    .expect("upsample");
            let expected = conv
                .forward(&runtime, &upsampled, VaeEvaluationMode::Lazy)
                .expect("full upsample conv");
            let actual = conv
                .forward_nearest_2x_upsample_with_strip_rows(&runtime, input, out_strip_rows)
                .expect("strip upsample conv");
            assert_arrays_match(&runtime, &actual, &expected, tolerance, "strip_upsample");
        }
    }

    // Negative: reject zero strip height and odd upsample strip height.
    let weight = synthetic_f32(&runtime, &[8, 3, 3, 8], 1, MlxDtype::Float32);
    let bias = synthetic_f32(&runtime, &[8], 2, MlxDtype::Float32);
    let conv = ChannelLastConv2d::from_ohwi_tensors(weight, bias, "neg_conv", 8, 8, 3, 1)
        .expect("neg conv");
    let sample = synthetic_f32(&runtime, &[1, 4, 4, 8], 3, MlxDtype::Float32);
    assert!(
        conv.forward_consuming_with_strip_rows(&runtime, sample, 0)
            .is_err()
    );
    let sample_odd = synthetic_f32(&runtime, &[1, 4, 4, 8], 4, MlxDtype::Float32);
    assert!(
        conv.forward_nearest_2x_upsample_with_strip_rows(&runtime, sample_odd, 3)
            .is_err()
    );
}
