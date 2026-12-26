//! GPU exactness and negative boundary tests for FLUX.2 Klein's fused NHWC
//! 32-group GroupNorm (+ optional `SiLU`) kernels against the composed MLX
//! reference equation (#1915).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::Flux2KleinVaeKernels;
use crate::vae::normalization::composed_group_norm_fallback;

const TEST_ACTIVE_MEMORY_LIMIT_BYTES: usize = 512 * 1024 * 1024;
const TEST_BUFFER_CACHE_LIMIT_BYTES: usize = 64 * 1024 * 1024;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(
            TEST_ACTIVE_MEMORY_LIMIT_BYTES,
            TEST_BUFFER_CACHE_LIMIT_BYTES,
        )
        .expect("kernel test limits should be valid"),
    )
    .expect("MLX runtime should initialize")
}

fn synthetic_tensor(
    runtime: &MlxRuntime,
    shape: [i32; 4],
    seed: usize,
    offset: f32,
    amplitude: f32,
    dtype: MlxDtype,
) -> MlxArray {
    let element_count = shape.iter().map(|&dim| dim as usize).product::<usize>();
    let values: Vec<f32> = (0..element_count)
        .map(|index| {
            let phase = ((index * 37 + seed * 17) % 101) as f32 / 50.0 - 1.0;
            offset + phase * amplitude
        })
        .collect();
    let f32_tensor = runtime
        .array_from_f32(&values, &shape)
        .expect("synthetic f32 tensor");
    if dtype == MlxDtype::Float32 {
        f32_tensor
    } else {
        runtime
            .astype(&f32_tensor, dtype)
            .expect("cast to target dtype")
    }
}

fn bf16_tolerance(expected_value: f32) -> f32 {
    let one_ulp = expected_value.abs() * (1.0_f32 / 128.0);
    (2.0 * one_ulp).max(1.5e-2)
}

fn assert_matches_fallback(
    runtime: &MlxRuntime,
    kernels: &Flux2KleinVaeKernels,
    shape: [i32; 4],
    offset: f32,
    amplitude: f32,
    dtype: MlxDtype,
    apply_silu: bool,
) {
    let channels = shape[3] as usize;
    let weight_vals: Vec<f32> = (0..channels)
        .map(|index| 0.5 + (index % 31) as f32 * 0.04)
        .collect();
    let bias_vals: Vec<f32> = (0..channels)
        .map(|index| -0.3 + (index % 19) as f32 * 0.03)
        .collect();
    let weight = runtime
        .array_from_f32(&weight_vals, &[channels as i32])
        .expect("weight");
    let bias = runtime
        .array_from_f32(&bias_vals, &[channels as i32])
        .expect("bias");
    let input = synthetic_tensor(
        runtime,
        shape,
        channels + shape[1] as usize,
        offset,
        amplitude,
        dtype,
    );

    let expected =
        composed_group_norm_fallback(runtime, &input, channels, &weight, &bias, apply_silu)
            .expect("composed fallback");
    let actual = kernels
        .group_norm(runtime, &input, &weight, &bias, channels, apply_silu)
        .expect("fused group_norm");

    let got = runtime
        .astype(&actual, MlxDtype::Float32)
        .expect("actual f32")
        .to_vec_f32()
        .expect("actual vec");
    let want = if offset == 0.0 {
        runtime
            .astype(&expected, MlxDtype::Float32)
            .expect("expected f32")
            .to_vec_f32()
            .expect("expected vec")
    } else {
        // At large offsets (mean >> std), MLX's unshifted layer_norm loses FP32
        // variance precision; verify our shifted-origin kernel against FP64 directly.
        reference_group_norm_f64(runtime, &input, &weight_vals, &bias_vals, apply_silu)
    };
    assert_eq!(got.len(), want.len());
    for (index, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let tolerance = match dtype {
            MlxDtype::BFloat16 => bf16_tolerance(w),
            _ if offset != 0.0 => {
                // One FP32 ULP in `group_mean` scales by `1 / std` during normalization.
                let conditioning = (offset.abs() / amplitude.max(1e-3)).max(1.0);
                (conditioning * f32::EPSILON * 4.0).max(1e-4 * w.abs().max(1.0))
            }
            _ => 1e-4 * w.abs().max(1.0),
        };
        assert!(
            (g - w).abs() <= tolerance,
            "shape={shape:?} dtype={dtype:?} silu={apply_silu} offset={offset} idx={index}: got {g} vs {w} (tol {tolerance})"
        );
    }
}

fn reference_group_norm_f64(
    runtime: &MlxRuntime,
    input: &MlxArray,
    weight_vals: &[f32],
    bias_vals: &[f32],
    apply_silu: bool,
) -> Vec<f32> {
    let shape = input.shape();
    let (batch, height, width, channels) = (
        shape[0] as usize,
        shape[1] as usize,
        shape[2] as usize,
        shape[3] as usize,
    );
    let group_count = 32_usize;
    let group_width = channels / group_count;
    let spatial = height * width;
    let values = runtime
        .astype(input, MlxDtype::Float32)
        .expect("input f32")
        .to_vec_f32()
        .expect("input vec");
    let mut output = vec![0.0_f32; values.len()];
    for b in 0..batch {
        for g in 0..group_count {
            let mut sum = 0.0_f64;
            let count = (spatial * group_width) as f64;
            for p in 0..spatial {
                let row = (b * spatial + p) * channels + g * group_width;
                for c in 0..group_width {
                    sum += f64::from(values[row + c]);
                }
            }
            let mean = sum / count;
            let mut var_sum = 0.0_f64;
            for p in 0..spatial {
                let row = (b * spatial + p) * channels + g * group_width;
                for c in 0..group_width {
                    let diff = f64::from(values[row + c]) - mean;
                    var_sum += diff * diff;
                }
            }
            let inv_std = 1.0_f64 / (var_sum / count + 1e-6_f64).sqrt();
            for p in 0..spatial {
                let row = (b * spatial + p) * channels + g * group_width;
                for c in 0..group_width {
                    let ch = g * group_width + c;
                    let norm = (f64::from(values[row + c]) - mean) * inv_std;
                    let y = norm * f64::from(weight_vals[ch]) + f64::from(bias_vals[ch]);
                    let final_y = if apply_silu {
                        y / (1.0_f64 + (-y).exp())
                    } else {
                        y
                    };
                    output[row + c] = final_y as f32;
                }
            }
        }
    }
    output
}

#[test]
#[file_serial]
fn should_match_composed_group_norm_across_widths_dtypes_silu_and_boundary_shapes() {
    let runtime = test_runtime();
    let kernels = Flux2KleinVaeKernels::declare().expect("VAE kernels declare");
    if !kernels.is_metal_available() {
        return;
    }

    // Positive & multi-chunk shapes across all decoder widths, dtypes, and SiLU modes.
    for &channels in &[128_i32, 256, 512] {
        for shape in [
            [1, 5, 7, channels],
            [1, 13, 19, channels],
            [1, 32, 17, channels],
        ] {
            for dtype in [MlxDtype::BFloat16, MlxDtype::Float32] {
                for apply_silu in [false, true] {
                    assert_matches_fallback(&runtime, &kernels, shape, 0.0, 3.0, dtype, apply_silu);
                }
            }
        }
    }

    // Boundary: partial-tail threadgroups and multi-chunk stride (> 256 chunks).
    for (shape, dtype, apply_silu) in [
        ([1, 1, 1, 128], MlxDtype::Float32, false),
        ([1, 3, 5, 256], MlxDtype::BFloat16, true),
        ([1, 128, 128, 128], MlxDtype::BFloat16, true),
    ] {
        assert_matches_fallback(&runtime, &kernels, shape, 0.0, 2.5, dtype, apply_silu);
    }

    // Boundary: large constant offset with tiny variance exercises shifted-origin stability.
    assert_matches_fallback(
        &runtime,
        &kernels,
        [1, 19, 17, 128],
        100.0,
        0.05,
        MlxDtype::Float32,
        false,
    );
    assert_matches_fallback(
        &runtime,
        &kernels,
        [2, 13, 11, 256],
        -50.0,
        0.2,
        MlxDtype::Float32,
        true,
    );

    // Boundary: all-zero input hits epsilon floor cleanly without NaN/Inf.
    let zeros = runtime
        .zeros(&[1, 4, 4, 128], MlxDtype::BFloat16)
        .expect("zeros");
    let weight = runtime
        .full(&[128], 2.0, MlxDtype::Float32)
        .expect("weight");
    let bias = runtime.full(&[128], 0.5, MlxDtype::Float32).expect("bias");
    let zero_out = kernels
        .group_norm(&runtime, &zeros, &weight, &bias, 128, false)
        .expect("zero group_norm");
    let zero_vals = runtime
        .astype(&zero_out, MlxDtype::Float32)
        .expect("zero f32")
        .to_vec_f32()
        .expect("zero vec");
    assert!(zero_vals.iter().all(|&value| value == 0.5));
}

#[test]
#[file_serial]
fn should_reject_unsupported_channels_dtypes_and_mismatched_affine_shapes() {
    let runtime = test_runtime();
    let kernels = Flux2KleinVaeKernels::declare().expect("VAE kernels declare");
    if !kernels.is_metal_available() {
        return;
    }

    let bad_channels = synthetic_tensor(&runtime, [1, 4, 4, 64], 1, 0.0, 1.0, MlxDtype::BFloat16);
    let weight_64 = runtime.zeros(&[64], MlxDtype::Float32).expect("weight 64");
    let bias_64 = runtime.zeros(&[64], MlxDtype::Float32).expect("bias 64");
    assert!(
        kernels
            .group_norm(&runtime, &bad_channels, &weight_64, &bias_64, 64, false)
            .is_err()
    );

    let valid_input = synthetic_tensor(&runtime, [1, 4, 4, 128], 2, 0.0, 1.0, MlxDtype::BFloat16);
    let weight_128 = runtime
        .zeros(&[128], MlxDtype::Float32)
        .expect("weight 128");
    let bias_128 = runtime.zeros(&[128], MlxDtype::Float32).expect("bias 128");
    let weight_bf16 = runtime
        .astype(&weight_128, MlxDtype::BFloat16)
        .expect("weight bf16");
    assert!(
        kernels
            .group_norm(&runtime, &valid_input, &weight_bf16, &bias_128, 128, false)
            .is_err()
    );
    assert!(
        kernels
            .group_norm(&runtime, &valid_input, &weight_128, &bias_64, 128, false)
            .is_err()
    );

    let fp16_input = runtime
        .astype(&valid_input, MlxDtype::Float16)
        .expect("fp16 input");
    assert!(
        kernels
            .group_norm(&runtime, &fp16_input, &weight_128, &bias_128, 128, false)
            .is_err()
    );
}

#[test]
#[file_serial]
#[ignore = "runs full-resolution FLUX.2 Klein VAE GroupNorm Metal contract via `cargo contract flux2-klein-vae-kernels`"]
fn should_verify_flux2_klein_vae_group_norm_contract_at_1024x1024() {
    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(3 * 1024 * 1024 * 1024, 256 * 1024 * 1024)
            .expect("contract limits should be valid"),
    )
    .expect("MLX runtime should initialize");
    let kernels = Flux2KleinVaeKernels::declare().expect("VAE kernels declare");
    assert!(
        kernels.is_metal_available(),
        "flux2-klein-vae-kernels contract requires Metal"
    );
    for (shape, apply_silu) in [
        ([1, 1024, 1024, 128], true),
        ([1, 1024, 1024, 256], true),
        ([1, 512, 512, 512], false),
    ] {
        assert_matches_fallback(
            &runtime,
            &kernels,
            shape,
            0.25,
            2.0,
            MlxDtype::BFloat16,
            apply_silu,
        );
    }
}
