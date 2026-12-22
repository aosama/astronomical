//! Unit and GPU parity tests for the fused 2-launch HC decode kernels.

use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use super::{HcDecodeKernels, choose_launch_geometry};
use crate::qwen4_exp::hc_decode_proof::{
    all_outputs_within_tolerance, composed_hc_from_lanes, matches_composed_with_write_back,
    matches_composed_without_write_back, proven_hc_decode_kernels, synthetic_bf16,
    synthetic_quantized_projection,
};
use crate::qwen4_exp::hyper_connection::HyperConnectionWeights;

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap();
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

#[test]
fn should_choose_valid_hc_decode_tiling_for_qwen4_and_flash_next() {
    assert_eq!(
        choose_launch_geometry(1, 2048, 8192, 256, 8, true),
        Some((1, 1, 32, 320))
    );
    assert_eq!(
        choose_launch_geometry(3, 2048, 8192, 256, 8, true),
        Some((3, 2, 32, 320))
    );
    assert_eq!(
        choose_launch_geometry(6, 2048, 8192, 256, 8, true),
        Some((6, 4, 128, 320))
    );
    assert_eq!(
        choose_launch_geometry(8, 2048, 8192, 256, 8, true),
        Some((8, 4, 128, 320))
    );
    assert_eq!(
        choose_launch_geometry(16, 2048, 8192, 256, 8, true),
        Some((8, 4, 128, 320))
    );
    assert_eq!(
        choose_launch_geometry(4, 2560, 10240, 256, 4, true),
        Some((4, 2, 128, 320))
    );
    assert_eq!(
        choose_launch_geometry(1, 20_000, 80_000, 256, 8, true),
        None
    );
    // Negative: non-positive dimensions/rows and invalid bit widths return None instead of panicking.
    assert_eq!(choose_launch_geometry(0, 2048, 8192, 256, 8, true), None);
    assert_eq!(choose_launch_geometry(-1, 2048, 8192, 256, 8, true), None);
    assert_eq!(choose_launch_geometry(1, 2048, 8192, 256, 0, true), None);
    assert_eq!(choose_launch_geometry(1, 2048, 8192, 256, 33, true), None);
    assert_eq!(choose_launch_geometry(1, 2048, 8192, 256, 3, true), None);
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_prove_hc_decode_kernels_on_gpu_for_both_launch_variants() {
    let runtime = test_runtime();
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = proven_hc_decode_kernels(&runtime, rms_norm_epsilon)
        .expect("HC decode proof runs without error")
        .expect("HC decode startup proof must pass on GPU");

    let (hidden_width, lane_count, lowrank_width) = (512_i32, 4_i32, 128_i32);
    let total_width = hidden_width * lane_count;
    let connection = HyperConnectionWeights {
        mix_down: synthetic_quantized_projection(&runtime, lowrank_width, total_width, 11).unwrap(),
        mix_up: synthetic_quantized_projection(&runtime, total_width, lowrank_width, 17).unwrap(),
        write_back: Some(
            synthetic_quantized_projection(&runtime, lane_count, total_width, 23).unwrap(),
        ),
        fused_down_and_write_back: None,
    };
    let norm_scale_float32 = runtime
        .array_from_f32(&vec![1.05_f32; total_width as usize], &[total_width])
        .unwrap();
    for row_count in [1_i32, 2_i32, 3_i32, 4_i32, 6_i32, 8_i32, 16_i32] {
        assert!(
            matches_composed_without_write_back(
                &runtime,
                &kernels,
                &connection,
                &norm_scale_float32,
                row_count,
                rms_norm_epsilon,
            )
            .unwrap(),
            "norm_down parity failed for row_count={row_count}"
        );
        assert!(
            matches_composed_with_write_back(
                &runtime,
                &kernels,
                &connection,
                &norm_scale_float32,
                row_count,
                rms_norm_epsilon,
            )
            .unwrap(),
            "write_norm_down parity failed for row_count={row_count}"
        );
    }
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_final_mixer_without_write_back_projection() {
    let runtime = test_runtime();
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = HcDecodeKernels::declare(rms_norm_epsilon).unwrap();
    let (hidden_width, lane_count, lowrank_width) = (512_i32, 4_i32, 128_i32);
    let total_width = hidden_width * lane_count;
    let final_mixer = HyperConnectionWeights {
        mix_down: synthetic_quantized_projection(&runtime, lowrank_width, total_width, 41).unwrap(),
        mix_up: synthetic_quantized_projection(&runtime, total_width, lowrank_width, 43).unwrap(),
        write_back: None,
        fused_down_and_write_back: None,
    };
    let norm_scale_float32 = runtime
        .array_from_f32(&vec![1.0_f32; total_width as usize], &[total_width])
        .unwrap();
    let lanes = synthetic_bf16(&runtime, &[1, 2, total_width], 59, 1.0).unwrap();
    let fused = kernels
        .read_lanes(
            &runtime,
            &lanes,
            &norm_scale_float32,
            &final_mixer,
            lane_count,
            hidden_width,
            rms_norm_epsilon,
            None,
        )
        .unwrap()
        .expect("final mixer without write_back applies");
    let (reference_normalized, reference_block, _) = composed_hc_from_lanes(
        &runtime,
        &lanes,
        &norm_scale_float32,
        &final_mixer,
        rms_norm_epsilon,
    )
    .unwrap();
    assert!(
        all_outputs_within_tolerance(
            &runtime,
            &[
                (&fused.normalized_lanes, &reference_normalized, 1.6e-2),
                (&fused.block_input, &reference_block, 1.6e-2),
            ],
        )
        .unwrap()
    );
}

#[test]
#[serial_test::file_serial]
fn should_return_none_when_hc_decode_contract_preconditions_fail() {
    let runtime = test_runtime();
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = HcDecodeKernels::declare(rms_norm_epsilon).unwrap();
    let (hidden_width, lane_count, lowrank_width) = (512_i32, 4_i32, 128_i32);
    let total_width = hidden_width * lane_count;
    let connection = HyperConnectionWeights {
        mix_down: synthetic_quantized_projection(&runtime, lowrank_width, total_width, 11).unwrap(),
        mix_up: synthetic_quantized_projection(&runtime, total_width, lowrank_width, 17).unwrap(),
        write_back: None,
        fused_down_and_write_back: None,
    };
    let norm_scale_float32 = runtime
        .array_from_f32(&vec![1.0_f32; total_width as usize], &[total_width])
        .unwrap();
    let norm_scale_bf16 = runtime
        .astype(&norm_scale_float32, MlxDtype::BFloat16)
        .unwrap();
    let single_row_lanes = synthetic_bf16(&runtime, &[1, 1, total_width], 13, 1.0).unwrap();
    let oversized_lanes = synthetic_bf16(&runtime, &[1, 17, total_width], 15, 1.0).unwrap();

    // Mismatched epsilon, non-float32 scale, unsupported lane count, and >16 rows all fall back cleanly.
    assert!(
        kernels
            .read_lanes(
                &runtime,
                &single_row_lanes,
                &norm_scale_float32,
                &connection,
                lane_count,
                hidden_width,
                1e-5_f32,
                None,
            )
            .unwrap()
            .is_none()
    );
    assert!(
        kernels
            .read_lanes(
                &runtime,
                &single_row_lanes,
                &norm_scale_bf16,
                &connection,
                lane_count,
                hidden_width,
                rms_norm_epsilon,
                None,
            )
            .unwrap()
            .is_none()
    );
    assert!(
        kernels
            .read_lanes(
                &runtime,
                &single_row_lanes,
                &norm_scale_float32,
                &connection,
                2,
                hidden_width,
                rms_norm_epsilon,
                None,
            )
            .unwrap()
            .is_none()
    );
    assert!(
        kernels
            .read_lanes(
                &runtime,
                &oversized_lanes,
                &norm_scale_float32,
                &connection,
                lane_count,
                hidden_width,
                rms_norm_epsilon,
                None,
            )
            .unwrap()
            .is_none()
    );
    // Negative: `hidden_width = 48` is not a multiple of `group_size = 64` even though `4 * 48 = 192` is.
    let unaligned_total = 4 * 48_i32;
    let unaligned_connection = HyperConnectionWeights {
        mix_down: synthetic_quantized_projection(&runtime, 64, unaligned_total, 71).unwrap(),
        mix_up: synthetic_quantized_projection(&runtime, unaligned_total, 64, 73).unwrap(),
        write_back: None,
        fused_down_and_write_back: None,
    };
    let unaligned_scale = runtime
        .array_from_f32(&vec![1.0_f32; unaligned_total as usize], &[unaligned_total])
        .unwrap();
    let unaligned_lanes = synthetic_bf16(&runtime, &[1, 1, unaligned_total], 79, 1.0).unwrap();
    assert!(
        kernels
            .read_lanes(
                &runtime,
                &unaligned_lanes,
                &unaligned_scale,
                &unaligned_connection,
                4,
                48,
                rms_norm_epsilon,
                None,
            )
            .unwrap()
            .is_none()
    );
}

fn wrap_quantized_projection(
    packed_weight: mlx_bridge::MlxArray,
    quantization_scales: mlx_bridge::MlxArray,
    quantization_biases: mlx_bridge::MlxArray,
    quantization_bits: i32,
) -> crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection {
    use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
    use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;

    Qwen3_5DenseProjection::named(
        "proof_hc_bits",
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_group_size: 64,
            quantization_bits,
        },
    )
}

fn synthetic_quantized_projection_with_bits(
    runtime: &MlxRuntime,
    row_count: i32,
    column_count: i32,
    bits: i32,
    seed: u32,
) -> crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection {
    let dense = synthetic_bf16(runtime, &[row_count, column_count], seed, 0.2).unwrap();
    let (packed_weight, quantization_scales, quantization_biases) =
        runtime.quantize_affine(&dense, 64, bits).unwrap();
    wrap_quantized_projection(
        packed_weight,
        quantization_scales,
        quantization_biases,
        bits,
    )
}

fn build_fused_hc_connection_for_test(
    runtime: &MlxRuntime,
    total_width: i32,
    lowrank_width: i32,
    lane_count: i32,
    bits: i32,
) -> HyperConnectionWeights {
    use crate::qwen3_5_core::model_math::fused_projections::FusedDownAndWriteBack;

    let combined_rows = lowrank_width + lane_count;
    let combined_dense = synthetic_bf16(runtime, &[combined_rows, total_width], 83, 0.2).unwrap();
    let down_dense = runtime
        .slice(
            &combined_dense,
            &[0, 0],
            &[lowrank_width, total_width],
            &[1, 1],
        )
        .unwrap();
    let wb_dense = runtime
        .slice(
            &combined_dense,
            &[lowrank_width, 0],
            &[combined_rows, total_width],
            &[1, 1],
        )
        .unwrap();
    let (dw, ds, db) = runtime.quantize_affine(&down_dense, 64, bits).unwrap();
    let (ww, ws, wb) = runtime.quantize_affine(&wb_dense, 64, bits).unwrap();
    let (cw, cs, cb) = runtime.quantize_affine(&combined_dense, 64, bits).unwrap();
    HyperConnectionWeights {
        mix_down: wrap_quantized_projection(dw, ds, db, bits),
        mix_up: synthetic_quantized_projection_with_bits(
            runtime,
            total_width,
            lowrank_width,
            bits,
            97,
        ),
        write_back: Some(wrap_quantized_projection(ww, ws, wb, bits)),
        fused_down_and_write_back: Some(FusedDownAndWriteBack {
            combined: wrap_quantized_projection(cw, cs, cb, bits),
            mix_down_width: lowrank_width,
            write_back_width: lane_count,
        }),
    }
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_for_qwen4_nc32_simd_sum_non_pow2_chunks_and_4bit_on_gpu() {
    let runtime = test_runtime();
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = HcDecodeKernels::declare(rms_norm_epsilon).unwrap();
    let (hidden_width, lane_count) = (512_i32, 4_i32);
    let total_width = hidden_width * lane_count;
    let norm_scale = runtime
        .array_from_f32(&vec![1.05_f32; total_width as usize], &[total_width])
        .unwrap();

    // Production Qwen4 `R = 256, BITS = 8` (`NC = 32` `simd_sum` path, `RM = 6, 8`, `NO = 128`,
    // `RPS = 4`), `R = 192, BITS = 8` (`NC = 24` non-SIMD fallback), and `BITS = 4` (`w32`).
    for (lowrank_width, bits, row_counts) in [
        (256_i32, 8_i32, &[6_i32, 8][..]),
        (192_i32, 8_i32, &[4_i32]),
        (256_i32, 4_i32, &[4_i32]),
    ] {
        let connection = build_fused_hc_connection_for_test(
            &runtime,
            total_width,
            lowrank_width,
            lane_count,
            bits,
        );
        for &row_count in row_counts {
            assert!(
                matches_composed_with_write_back(
                    &runtime,
                    &kernels,
                    &connection,
                    &norm_scale,
                    row_count,
                    rms_norm_epsilon,
                )
                .unwrap(),
                "HC parity failed for R={lowrank_width} bits={bits} M={row_count}"
            );
        }
    }
}
