use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use super::{GdnRmsNormGateRequest, MixerOutChannelMajorKernels};
use crate::qwen3_5_core::model_math::fused_norm_rope_and_gate::FusedNormRopeAndGateKernels;

fn max_abs_diff(runtime: &MlxRuntime, actual: &MlxArray, expected: &MlxArray) -> f32 {
    crate::qwen3_5_core::model_math::fused_moe_decode_proof::maximum_bf16_absolute_difference(
        runtime, actual, expected,
    )
    .expect("max diff")
}

fn reference_channel_major_tiles_fp16(
    runtime: &MlxRuntime,
    token_major: &MlxArray,
    tile_width: i32,
) -> MlxArray {
    let shape = token_major.shape();
    let tile_count = shape[1] / tile_width;
    let channel_count = shape[2];
    let fp16 = runtime
        .astype(token_major, MlxDtype::Float16)
        .expect("fp16");
    let tiled = runtime
        .reshape(&fp16, &[tile_count, tile_width, channel_count])
        .expect("reshape");
    runtime
        .transpose_axes(&tiled, &[0, 2, 1])
        .expect("transpose")
}

fn setup_metal_test_kernels() -> Option<(MlxRuntime, MixerOutChannelMajorKernels)> {
    let runtime = test_runtime();
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return None;
    }
    let kernels =
        MixerOutChannelMajorKernels::declare(&runtime).expect("declare mixer out kernels");
    Some((runtime, kernels))
}

fn random_tensor(
    runtime: &MlxRuntime,
    seed: u64,
    shape: &[i32],
    dtype: MlxDtype,
    mean: f32,
    std_dev: f32,
) -> MlxArray {
    let key = runtime.random_key(seed).expect("random key");
    runtime
        .random_normal(shape, dtype, mean, std_dev, &key)
        .expect("random normal")
}

fn reference_token_major_from_tiles(
    runtime: &MlxRuntime,
    source: &MlxArray,
    result_dtype: MlxDtype,
) -> MlxArray {
    let shape = source.shape();
    let transposed = runtime
        .transpose_axes(source, &[0, 2, 1])
        .expect("transpose");
    let reshaped = runtime
        .reshape(&transposed, &[1, shape[0] * shape[2], shape[1]])
        .expect("reshape");
    runtime.astype(&reshaped, result_dtype).expect("cast")
}

#[test]
#[file_serial]
fn should_match_fused_gdn_rms_norm_gated_output_channel_major_fp16_exactly() {
    let Some((runtime, kernels)) = setup_metal_test_kernels() else {
        return;
    };
    let epsilon = 1e-6_f32;
    let baseline = FusedNormRopeAndGateKernels::declare_with_mixer_out(&runtime, epsilon, 10_000.0)
        .expect("declare baseline kernels");
    let epsilon_param = runtime.array_from_f32(&[epsilon], &[1]).expect("eps");

    let (tile_width, tile_count, value_heads, head_dim) = (64, 2, 32, 128);
    let token_count = tile_width * tile_count;
    let channels = value_heads * head_dim;
    let gate_col_offset = 8_192;
    let total_fused_cols = gate_col_offset + channels + 64;

    let recurrent = random_tensor(
        &runtime,
        701,
        &[1, token_count, value_heads, head_dim],
        MlxDtype::BFloat16,
        0.0,
        1.2,
    );
    let fused_inputs = random_tensor(
        &runtime,
        702,
        &[1, token_count, total_fused_cols],
        MlxDtype::BFloat16,
        0.0,
        1.5,
    );
    let norm_weight = random_tensor(&runtime, 703, &[head_dim], MlxDtype::BFloat16, 1.0, 0.2);

    let expected_token_major = baseline
        .try_rms_norm_gated_output_from_fused(
            &runtime,
            &recurrent,
            &fused_inputs,
            gate_col_offset,
            &norm_weight,
            true,
        )
        .expect("baseline fused")
        .expect("baseline active");
    let expected = reference_channel_major_tiles_fp16(&runtime, &expected_token_major, tile_width);

    let gate_request = GdnRmsNormGateRequest {
        recurrent_output: &recurrent,
        output_gate: &fused_inputs,
        norm_weight: &norm_weight,
        uses_sigmoid_gate: true,
        gate_column_offset: gate_col_offset,
    };
    let actual = kernels
        .try_rms_norm_gated_output_channel_major_fp16(
            &runtime,
            &epsilon_param,
            &gate_request,
            tile_width,
        )
        .expect("channel major kernel")
        .expect("channel major active");

    assert_eq!(actual.shape(), vec![tile_count, channels, tile_width]);
    assert_eq!(actual.dtype(), MlxDtype::Float16);
    let diff = max_abs_diff(&runtime, &actual, &expected);
    assert_eq!(
        diff, 0.0,
        "channel-major GDN rms_norm_gated_output must match bit-for-bit, got diff={diff}"
    );
}

#[test]
#[file_serial]
fn should_match_full_attention_gate_channel_major_fp16_exactly() {
    let Some((runtime, kernels)) = setup_metal_test_kernels() else {
        return;
    };
    let (tile_width, tile_count, heads, head_dim) = (64, 2, 16, 256);
    let token_count = tile_width * tile_count;
    let channels = heads * head_dim;

    let attended = random_tensor(
        &runtime,
        801,
        &[1, heads, token_count, head_dim],
        MlxDtype::BFloat16,
        0.0,
        1.1,
    );
    let output_gate = random_tensor(
        &runtime,
        802,
        &[1, token_count, channels],
        MlxDtype::BFloat16,
        0.0,
        1.4,
    );

    let merged = runtime
        .reshape(
            &runtime
                .transpose_axes(&attended, &[0, 2, 1, 3])
                .expect("transpose"),
            &[1, token_count, channels],
        )
        .expect("reshape");
    let expected_gated = runtime
        .multiply(&merged, &runtime.sigmoid(&output_gate).expect("sigmoid"))
        .expect("mul");
    let expected = reference_channel_major_tiles_fp16(&runtime, &expected_gated, tile_width);

    let actual = kernels
        .try_attention_gate_channel_major_fp16(&runtime, &attended, &output_gate, tile_width)
        .expect("attn gate channel major")
        .expect("attn gate active");

    assert_eq!(actual.shape(), vec![tile_count, channels, tile_width]);
    assert_eq!(actual.dtype(), MlxDtype::Float16);
    let diff = max_abs_diff(&runtime, &actual, &expected);
    assert_eq!(
        diff, 0.0,
        "full-attention channel-major gate must match MLX sigmoid*mul bit-for-bit, got diff={diff}"
    );
}

#[test]
#[file_serial]
fn should_match_channel_major_tiles_to_token_major_bit_for_bit_across_dtypes() {
    let Some((runtime, kernels)) = setup_metal_test_kernels() else {
        return;
    };
    let (tile_count, channels, tile_width) = (3, 256, 64);
    let source = random_tensor(
        &runtime,
        901,
        &[tile_count, channels, tile_width],
        MlxDtype::Float16,
        0.0,
        2.0,
    );

    for result_dtype in [MlxDtype::BFloat16, MlxDtype::Float16, MlxDtype::Float32] {
        let expected = reference_token_major_from_tiles(&runtime, &source, result_dtype);
        let actual = kernels
            .try_channel_major_tiles_to_token_major(&runtime, &source, None, result_dtype)
            .expect("tiled transpose kernel")
            .expect("kernel active");

        assert_eq!(actual.shape(), vec![1, tile_count * tile_width, channels]);
        assert_eq!(actual.dtype(), result_dtype);
        let diff = max_abs_diff(&runtime, &actual, &expected);
        assert_eq!(
            diff, 0.0,
            "channel_major_tiles_to_token_major must be bit-exact for {result_dtype:?}, got diff={diff}"
        );

        let residual = random_tensor(
            &runtime,
            902,
            &[1, tile_count * tile_width, channels],
            result_dtype,
            0.0,
            1.5,
        );
        let expected_with_residual = runtime.add(&residual, &expected).expect("reference add");
        let actual_with_residual = kernels
            .try_channel_major_tiles_to_token_major_with_residual(
                &runtime,
                &source,
                None,
                Some(&residual),
                result_dtype,
            )
            .expect("fused residual transpose kernel")
            .expect("fused residual kernel active");
        assert_eq!(
            max_abs_diff(&runtime, &actual_with_residual, &expected_with_residual),
            0.0,
            "fused residual add must match standalone add bit-for-bit for {result_dtype:?}"
        );
    }

    // Negative test: mismatched residual shape or dtype declines cleanly.
    let wrong_shape_residual = runtime
        .zeros(
            &[1, tile_count * tile_width - 32, channels],
            MlxDtype::BFloat16,
        )
        .expect("wrong shape");
    assert!(
        kernels
            .try_channel_major_tiles_to_token_major_with_residual(
                &runtime,
                &source,
                None,
                Some(&wrong_shape_residual),
                MlxDtype::BFloat16,
            )
            .expect("ok none")
            .is_none()
    );
}

#[test]
#[file_serial]
fn should_decline_ineligible_tile_widths_and_unaligned_channels_gracefully() {
    let runtime = test_runtime();
    let kernels =
        MixerOutChannelMajorKernels::declare(&runtime).expect("declare mixer out kernels");
    for bad_shape in [[2, 48, 64], [2, 64, 48]] {
        let bad_source = runtime.zeros(&bad_shape, MlxDtype::Float16).expect("zeros");
        assert!(
            kernels
                .try_channel_major_tiles_to_token_major(
                    &runtime,
                    &bad_source,
                    None,
                    MlxDtype::BFloat16,
                )
                .expect("ok none")
                .is_none(),
            "unaligned shape {bad_shape:?} must decline cleanly"
        );
    }
}

#[test]
#[file_serial]
fn should_unit_scale_and_restore_per_token_peaks_accurately_for_prescaled_w8a8() {
    let Some((runtime, kernels)) = setup_metal_test_kernels() else {
        return;
    };
    let (tile_count, channels, tile_width) = (2, 128, 64);
    let source = random_tensor(
        &runtime,
        955,
        &[tile_count, channels, tile_width],
        MlxDtype::Float16,
        0.0,
        12.0,
    );
    let (unit_scaled, token_peaks) = kernels
        .try_channel_major_fp16_unit_scale(&runtime, &source)
        .expect("unit scale")
        .expect("active");
    assert_eq!(unit_scaled.shape(), vec![tile_count, channels, tile_width]);
    assert_eq!(token_peaks.shape(), vec![tile_count, tile_width]);
    let scaled_vals = runtime
        .array_to_vec_f32(
            &runtime
                .astype(&unit_scaled, MlxDtype::Float32)
                .expect("f32"),
        )
        .expect("vec");
    let max_scaled = scaled_vals.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(
        max_scaled <= 1.002,
        "unit-scaled fp16 activations must lie in [-1, 1], got max={max_scaled}"
    );
    let restored = kernels
        .try_channel_major_tiles_to_token_major(
            &runtime,
            &unit_scaled,
            Some(&token_peaks),
            MlxDtype::Float32,
        )
        .expect("restore")
        .expect("active");
    let expected = reference_token_major_from_tiles(&runtime, &source, MlxDtype::Float32);
    let diff = max_abs_diff(&runtime, &restored, &expected);
    assert!(
        diff <= 0.05,
        "unit_scale followed by peak-restoring transpose must recover original values, got diff={diff}"
    );
}

#[test]
#[file_serial]
fn should_round_trip_pooled_page_aligned_slab_through_channel_major_transpose_kernel() {
    let Some((runtime, kernels)) = setup_metal_test_kernels() else {
        return;
    };
    let pool = neural_engine::page_aligned_fp16_pool::PageAlignedFp16Pool::new();
    let (tile_count, channels, tile_width) = (2_usize, 64_usize, 64_usize);
    let mut slab = pool.checkout(tile_count * channels * tile_width);
    for (index, slot) in slab.as_mut_slice().iter_mut().enumerate() {
        *slot = neural_engine::weights::half_precision::f32_to_f16_bits(
            ((index % 23) as f32 - 11.0) * 0.25,
        );
    }
    let channel_major = slab
        .into_mlx_array(&[tile_count as i32, channels as i32, tile_width as i32])
        .expect("managed zero-copy MLX array");
    let token_major = kernels
        .try_channel_major_tiles_to_token_major(&runtime, &channel_major, None, MlxDtype::BFloat16)
        .expect("transpose kernel")
        .expect("kernel active");
    runtime.evaluate_arrays(&[&token_major]).expect("eval");
    let values = runtime
        .array_to_vec_f32(
            &runtime
                .astype(&token_major, MlxDtype::Float32)
                .expect("cast"),
        )
        .expect("readback");
    assert_eq!(values.len(), tile_count * tile_width * channels);
    // Token 3 of tile 1, channel 5 came from index `1 * (64*64) + 5 * 64 + 3`.
    let source_index = channels * tile_width + 5 * tile_width + 3;
    let dest_index = (tile_width + 3) * channels + 5;
    let expected = ((source_index % 23) as f32 - 11.0) * 0.25;
    assert!(
        (values[dest_index] - expected).abs() <= 1e-2,
        "pooled slab value mismatch: got {}, expected {expected}",
        values[dest_index]
    );
}

#[test]
#[file_serial]
fn should_match_token_major_to_channel_major_fp16_plain_and_unit_scaled_exactly() {
    let Some((runtime, kernels)) = setup_metal_test_kernels() else {
        return;
    };
    let (tile_count, tile_width, channels) = (2_i32, 64_i32, 128_i32);
    let total_tokens = tile_count * tile_width;
    let source = random_tensor(
        &runtime,
        909,
        &[1, total_tokens, channels],
        MlxDtype::BFloat16,
        0.0,
        24.0,
    );
    let expected_plain = reference_channel_major_tiles_fp16(&runtime, &source, tile_width);
    let (actual_plain, no_peaks) = kernels
        .try_token_major_to_channel_major_fp16(&runtime, &source, tile_width, false)
        .expect("plain transpose kernel")
        .expect("kernel active");
    assert!(no_peaks.is_none());
    assert_eq!(max_abs_diff(&runtime, &actual_plain, &expected_plain), 0.0);

    // Fused unit-scale must match plain transpose + channel_major_fp16_unit_scale bit-for-bit.
    let (expected_scaled, expected_peaks) = kernels
        .try_channel_major_fp16_unit_scale(&runtime, &expected_plain)
        .expect("reference unit scale")
        .expect("unit scale active");
    let (actual_scaled, actual_peaks) = kernels
        .try_token_major_to_channel_major_fp16(&runtime, &source, tile_width, true)
        .expect("fused unit scale kernel")
        .expect("kernel active");
    let actual_peaks = actual_peaks.expect("token peaks present");
    assert_eq!(max_abs_diff(&runtime, &actual_peaks, &expected_peaks), 0.0);
    assert_eq!(
        max_abs_diff(&runtime, &actual_scaled, &expected_scaled),
        0.0
    );

    // Zero-padded partial-tile round-trip (75 valid tokens across 2 x 64-token tiles)
    // must match unpadded values bit-for-bit on plain FP16 and accurately with unit-scale + residual.
    let unaligned_75 = random_tensor(
        &runtime,
        912,
        &[1, 75, channels],
        MlxDtype::BFloat16,
        0.0,
        8.0,
    );
    let (padded_plain, none_peaks) = kernels
        .try_token_major_to_channel_major_fp16(&runtime, &unaligned_75, tile_width, false)
        .expect("padded plain transpose")
        .expect("padded plain active");
    assert!(none_peaks.is_none());
    assert_eq!(padded_plain.shape(), vec![2, channels, tile_width]);
    let round_trip_plain = kernels
        .try_channel_major_tiles_to_token_major_for_valid_tokens(
            &runtime,
            &padded_plain,
            None,
            None,
            75,
            MlxDtype::BFloat16,
        )
        .expect("valid token transpose")
        .expect("valid token kernel active");
    assert_eq!(round_trip_plain.shape(), vec![1, 75, channels]);
    let expected_75_bf16 = runtime
        .astype(
            &runtime
                .astype(&unaligned_75, MlxDtype::Float16)
                .expect("fp16"),
            MlxDtype::BFloat16,
        )
        .expect("bf16");
    assert_eq!(
        max_abs_diff(&runtime, &round_trip_plain, &expected_75_bf16),
        0.0
    );

    let (padded_scaled, padded_peaks) = kernels
        .try_token_major_to_channel_major_fp16(&runtime, &unaligned_75, tile_width, true)
        .expect("padded scaled transpose")
        .expect("padded scaled active");
    let residual_75 = random_tensor(
        &runtime,
        913,
        &[1, 75, channels],
        MlxDtype::Float32,
        0.0,
        2.0,
    );
    let restored_75 = kernels
        .try_channel_major_tiles_to_token_major_for_valid_tokens(
            &runtime,
            &padded_scaled,
            padded_peaks.as_ref(),
            Some(&residual_75),
            75,
            MlxDtype::Float32,
        )
        .expect("restored 75")
        .expect("restored 75 active");
    let expected_restored_75 = runtime
        .add(
            &residual_75,
            &runtime
                .astype(&expected_75_bf16, MlxDtype::Float32)
                .expect("f32"),
        )
        .expect("add");
    assert!(max_abs_diff(&runtime, &restored_75, &expected_restored_75) <= 0.05);

    // Negative / sub-threshold boundary cases return None cleanly without error.
    let sub_threshold_tokens =
        random_tensor(&runtime, 910, &[1, 30, 128], MlxDtype::BFloat16, 0.0, 1.0);
    assert!(
        kernels
            .try_token_major_to_channel_major_fp16(&runtime, &sub_threshold_tokens, 64, false)
            .unwrap()
            .is_none()
    );
    let unaligned_channels = random_tensor(
        &runtime,
        911,
        &[1, 64, 96 - 4],
        MlxDtype::BFloat16,
        0.0,
        1.0,
    );
    assert!(
        kernels
            .try_token_major_to_channel_major_fp16(&runtime, &unaligned_channels, 64, true)
            .unwrap()
            .is_none()
    );
    assert!(
        kernels
            .try_token_major_to_channel_major_fp16(&runtime, &source, 0, false)
            .unwrap()
            .is_none()
    );
}
