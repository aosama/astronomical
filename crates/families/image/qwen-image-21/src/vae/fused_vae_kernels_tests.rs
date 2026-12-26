//! GPU exactness and negative boundary tests for `vae_l2_norm` (+ fused `SiLU`)
//! and `vae_dup_up_3d` against the composed reference equations (#3536).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::{DupUp3dParameters, QwenImage21VaeKernels};
use crate::kernel_probe::{
    bf16_one_ulp_tolerance, kernel_test_runtime as test_runtime, synthetic_kernel_test_tensor,
};
use crate::vae::rms_norm::composed_l2_norm_fallback;
use crate::vae::up_block::composed_dup_up_3d_fallback;

const L2_FLOOR: f32 = 1e-12;

fn synthetic_nhwc(
    runtime: &MlxRuntime,
    shape: [i32; 4],
    seed: usize,
    amplitude: f32,
    dtype: MlxDtype,
) -> MlxArray {
    synthetic_kernel_test_tensor(runtime, &shape, seed, amplitude, dtype)
}

#[test]
#[file_serial]
fn should_match_composed_vae_l2_norm_and_silu_across_all_decoder_widths_including_zero_floor() {
    let runtime = test_runtime();
    let kernels = QwenImage21VaeKernels::declare().expect("VAE kernels declare");
    if !kernels.is_metal_available() {
        return;
    }

    for &channels in &[144_usize, 288, 576, 1152] {
        let scale = (channels as f64).sqrt() as f32;
        let params = runtime
            .array_from_f32(&[L2_FLOOR, scale], &[2])
            .expect("params");
        let gamma_vals: Vec<f32> = (0..channels)
            .map(|idx| 0.5 + (idx % 37) as f32 * 0.04)
            .collect();
        let gamma = runtime
            .array_from_f32(&gamma_vals, &[channels as i32])
            .expect("gamma");

        let input = synthetic_nhwc(
            &runtime,
            [1, 5, 7, channels as i32],
            channels,
            3.5,
            MlxDtype::BFloat16,
        );
        for apply_silu in [false, true] {
            let expected = composed_l2_norm_fallback(&runtime, &input, &gamma, scale, apply_silu)
                .expect("composed l2_norm fallback");
            let actual = kernels
                .l2_norm(&runtime, &input, &gamma, &params, channels, apply_silu)
                .expect("fused l2_norm");
            let got = runtime
                .astype(&actual, MlxDtype::Float32)
                .expect("f32")
                .to_vec_f32()
                .expect("vec");
            let want = runtime
                .astype(&expected, MlxDtype::Float32)
                .expect("f32")
                .to_vec_f32()
                .expect("vec");
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                let allowed = bf16_one_ulp_tolerance(w, 2e-2);
                assert!(
                    (g - w).abs() <= allowed,
                    "C={channels} silu={apply_silu} idx={i}: got {g} vs {w}"
                );
            }
        }

        // Edge condition: all-zero input hits the 1e-12 L2 floor without NaN/Inf.
        let zeros = runtime
            .zeros(&[1, 2, 2, channels as i32], MlxDtype::BFloat16)
            .expect("zeros");
        let zero_out = kernels
            .l2_norm(&runtime, &zeros, &gamma, &params, channels, true)
            .expect("zero l2_norm");
        let zero_vals = runtime
            .astype(&zero_out, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("vec");
        assert!(zero_vals.iter().all(|&v| v == 0.0));
    }
}

#[test]
#[file_serial]
fn should_match_composed_vae_dup_up_3d_bit_for_bit_and_reject_invalid_geometries() {
    let runtime = test_runtime();
    let kernels = QwenImage21VaeKernels::declare().expect("VAE kernels declare");
    if !kernels.is_metal_available() {
        return;
    }

    let cases = [
        (1152_i32, 1152_i32, true),
        (1152, 576, true),
        (576, 288, false),
    ];
    for (in_c, out_c, temporal_upsample) in cases {
        let temporal_factor = if temporal_upsample { 2 } else { 1 };
        let factor = temporal_factor * 4;
        let repeats = (out_c * factor) / in_c;
        let params = DupUp3dParameters {
            output_channels: out_c,
            factor,
            temporal_offset: (temporal_factor - 1) * 4,
            channel_repeats: repeats,
        };
        let input = synthetic_nhwc(
            &runtime,
            [1, 5, 7, in_c],
            in_c as usize,
            4.0,
            MlxDtype::BFloat16,
        );
        let expected =
            composed_dup_up_3d_fallback(&runtime, &input, out_c, temporal_factor, repeats)
                .expect("composed dup_up_3d fallback");
        let actual = kernels
            .dup_up_3d(&runtime, &input, params)
            .expect("fused dup_up_3d");
        let got = runtime
            .astype(&actual, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("vec");
        let want = runtime
            .astype(&expected, MlxDtype::Float32)
            .expect("f32")
            .to_vec_f32()
            .expect("vec");
        assert_eq!(
            got, want,
            "dup_up_3d must match bit-for-bit for {in_c}->{out_c}"
        );
    }

    // Negative boundary checks.
    let bad_input = synthetic_nhwc(&runtime, [1, 4, 4, 100], 99, 1.0, MlxDtype::BFloat16);
    let gamma = runtime.zeros(&[100], MlxDtype::Float32).expect("gamma");
    let params = runtime.array_from_f32(&[L2_FLOOR, 10.0], &[2]).expect("p");
    assert!(
        kernels
            .l2_norm(&runtime, &bad_input, &gamma, &params, 100, false)
            .is_err(),
        "unsupported channel count must be rejected"
    );
    assert!(
        kernels
            .dup_up_3d(
                &runtime,
                &bad_input,
                DupUp3dParameters {
                    output_channels: 144,
                    factor: 4,
                    temporal_offset: 0,
                    channel_repeats: 5,
                }
            )
            .is_err(),
        "inconsistent dup_up_3d factor/repeats must be rejected"
    );
}
