//! GPU exactness contract tests for `astro_family_inkling2_head_l2_clip`.

#![cfg(target_os = "macos")]

use mlx_bridge::MlxDtype;
use serial_test::file_serial;

use crate::network::attention::head_l2_clip_kernel::{
    try_head_l2_clip, try_head_unit_rms_transpose,
};
use crate::network::attention::head_vectors::{
    clipped_key_heads_composed, query_heads_l2_composed, unit_value_heads_composed,
};
use crate::network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests::{
    assert_arrays_within_tolerance, test_mlx_runtime,
};
use crate::pack::AttentionShape;

fn shape_fixture() -> AttentionShape {
    AttentionShape {
        query_head_count: 24,
        key_value_head_count: 8,
        head_dimension: 128,
        sliding_window_tokens: 1_024,
        query_key_clip_threshold: 4.0,
        relative_clip_threshold: 4.0,
        log_scaling_alpha: 0.1,
        log_scaling_floor_tokens: 128.0,
    }
}

#[test]
#[file_serial]
fn should_match_composed_head_l2_clip_for_queries_keys_and_relative_states() {
    let runtime = test_mlx_runtime();
    let shape = shape_fixture();
    let tokens = 37_i32;

    let q_vals: Vec<f32> = (0..(tokens * 24 * 128))
        .map(|i| (((i * 17) % 101) as f32 - 50.0) * 0.15)
        .collect();
    let q_scale_vals: Vec<f32> = (0..(24 * 128))
        .map(|i| 0.5 + ((i % 29) as f32) * 0.04)
        .collect();
    let q_in = runtime
        .astype(
            &runtime
                .array_from_f32(&q_vals, &[1, tokens, 24 * 128])
                .expect("q"),
            MlxDtype::BFloat16,
        )
        .expect("cast q");
    let q_scale = runtime
        .astype(
            &runtime
                .array_from_f32(&q_scale_vals, &[24, 128])
                .expect("q scale"),
            MlxDtype::BFloat16,
        )
        .expect("cast q scale");

    for sharpen in [None, Some(512)] {
        let expected = query_heads_l2_composed(
            &runtime,
            &q_in,
            24,
            &q_scale,
            shape.query_key_clip_threshold,
            sharpen,
            &shape,
            true,
        )
        .expect("composed q");
        let actual = try_head_l2_clip(
            &runtime,
            &q_in,
            24,
            128,
            Some(&q_scale),
            shape.query_key_clip_threshold,
            sharpen,
            &shape,
            true,
        )
        .expect("fused q")
        .expect("q kernel active");
        assert_arrays_within_tolerance(
            &runtime,
            if sharpen.is_some() {
                "q_log_scaled"
            } else {
                "q_plain"
            },
            &expected,
            &actual,
            MlxDtype::BFloat16,
        );
    }

    // Keys (scalar scale = 1.0, transpose_out = true)
    let k_vals: Vec<f32> = (0..(tokens * 8 * 128))
        .map(|i| (((i * 13) % 89) as f32 - 44.0) * 0.2)
        .collect();
    let k_in = runtime
        .astype(
            &runtime
                .array_from_f32(&k_vals, &[1, tokens, 8 * 128])
                .expect("k"),
            MlxDtype::BFloat16,
        )
        .expect("cast k");
    let expected_k = clipped_key_heads_composed(&runtime, &k_in, &shape).expect("composed k");
    let actual_k = try_head_l2_clip(
        &runtime,
        &k_in,
        8,
        128,
        None,
        shape.query_key_clip_threshold,
        None,
        &shape,
        true,
    )
    .expect("fused k")
    .expect("k kernel active");
    assert_arrays_within_tolerance(&runtime, "keys", &expected_k, &actual_k, MlxDtype::BFloat16);

    // Values (unit RMS norm without weight, contiguous transposed `[1, 8, T, 128]`)
    let expected_v = unit_value_heads_composed(&runtime, &k_in, &shape, 1e-6).expect("composed v");
    let actual_v = try_head_unit_rms_transpose(&runtime, &k_in, 8, 128, 1e-6)
        .expect("fused v")
        .expect("v kernel active");
    assert_arrays_within_tolerance(
        &runtime,
        "values_unit_rms",
        &expected_v,
        &actual_v,
        MlxDtype::BFloat16,
    );
}
