use mlx_bridge::MlxDtype;
use serial_test::file_serial;

use super::super::{FusedNormRopeAndGateKernels, FusedQkvGateLayout, FusedQkvNormRopeRequest};
use super::{composed_qk_norm_rope, max_abs_diff, test_runtime};

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_fused_qkv_norm_rope_gate_across_dtypes_and_tree_positions() {
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return;
    }
    let runtime = test_runtime();
    let rope_base = 10_000_000.0_f32;
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, rms_norm_epsilon, rope_base)
        .expect("declare kernels");
    let (query_heads, kv_heads, head_dim, rotary_dimension) = (16_i32, 2_i32, 256_i32, 64_i32);
    let q_width = query_heads * 2 * head_dim;
    let kv_width = kv_heads * head_dim;

    for (
        token_count,
        io_dtype,
        weight_dtype,
        trailing_indexer_cols,
        rope_offset,
        use_tree_positions,
        tolerance,
    ) in [
        (
            1_i32,
            MlxDtype::BFloat16,
            MlxDtype::BFloat16,
            640_i32,
            4_096,
            false,
            2.5e-2_f32,
        ),
        (
            4_i32,
            MlxDtype::BFloat16,
            MlxDtype::Float32,
            0_i32,
            2_048,
            false,
            2.5e-2_f32,
        ),
        (
            8_i32,
            MlxDtype::BFloat16,
            MlxDtype::BFloat16,
            640_i32,
            0,
            true,
            2.5e-2_f32,
        ),
        (
            16_i32,
            MlxDtype::Float16,
            MlxDtype::Float16,
            640_i32,
            65_536,
            false,
            5e-3_f32,
        ),
        (
            2_i32,
            MlxDtype::Float32,
            MlxDtype::Float32,
            0_i32,
            128,
            false,
            1e-4_f32,
        ),
    ] {
        let total_cols = q_width + 2 * kv_width + trailing_indexer_cols;
        let key = runtime.random_key(3_190 + token_count as u64).expect("key");
        let combined = runtime
            .random_normal(&[1, token_count, total_cols], io_dtype, 0.0, 1.0, &key)
            .expect("combined");
        let qn_key = runtime.random_key(3_191).expect("qn");
        let kn_key = runtime.random_key(3_192).expect("kn");
        let q_weight = runtime
            .random_normal(&[head_dim], weight_dtype, 1.0, 0.2, &qn_key)
            .expect("qw");
        let k_weight = runtime
            .random_normal(&[head_dim], weight_dtype, 1.0, 0.2, &kn_key)
            .expect("kw");
        let tree_positions = use_tree_positions.then(|| {
            runtime
                .array_from_i32(&[50, 51, 51, 52, 52, 53, 53, 54], &[token_count])
                .expect("positions")
        });

        let fused = kernels
            .try_fused_qkv_norm_rope_gate(
                &runtime,
                &FusedQkvNormRopeRequest {
                    combined_qkv: &combined,
                    query_heads,
                    kv_heads,
                    head_dim,
                    query_norm_weight: &q_weight,
                    key_norm_weight: &k_weight,
                    token_position_offsets: tree_positions.as_ref(),
                    rotary_dimension,
                    rope_offset_tokens: rope_offset,
                    cast_back_to_input_dtype: true,
                    gate_layout: FusedQkvGateLayout::Interleaved,
                },
            )
            .expect("fused qkv")
            .expect("eligible");

        let q_and_gate = runtime
            .reshape(
                &runtime
                    .slice(
                        &combined,
                        &[0, 0, 0],
                        &[1, token_count, q_width],
                        &[1, 1, 1],
                    )
                    .expect("q slice"),
                &[1, token_count, query_heads, 2 * head_dim],
            )
            .expect("q reshape");
        let queries = runtime
            .slice(
                &q_and_gate,
                &[0, 0, 0, 0],
                &[1, token_count, query_heads, head_dim],
                &[1, 1, 1, 1],
            )
            .expect("q half");
        let expected_gate = runtime
            .reshape(
                &runtime
                    .slice(
                        &q_and_gate,
                        &[0, 0, 0, head_dim],
                        &[1, token_count, query_heads, 2 * head_dim],
                        &[1, 1, 1, 1],
                    )
                    .expect("gate half"),
                &[1, token_count, query_heads * head_dim],
            )
            .expect("gate flat");
        let keys = runtime
            .reshape(
                &runtime
                    .slice(
                        &combined,
                        &[0, 0, q_width],
                        &[1, token_count, q_width + kv_width],
                        &[1, 1, 1],
                    )
                    .expect("k slice"),
                &[1, token_count, kv_heads, head_dim],
            )
            .expect("k reshape");
        let values = runtime
            .reshape(
                &runtime
                    .slice(
                        &combined,
                        &[0, 0, q_width + kv_width],
                        &[1, token_count, q_width + 2 * kv_width],
                        &[1, 1, 1],
                    )
                    .expect("v slice"),
                &[1, token_count, kv_heads, head_dim],
            )
            .expect("v reshape");
        let expected_values = runtime.transpose_axes(&values, &[0, 2, 1, 3]).expect("vt");
        let (expected_queries, expected_keys) = composed_qk_norm_rope(
            &runtime,
            &queries,
            &keys,
            &q_weight,
            &k_weight,
            tree_positions.as_ref(),
            rotary_dimension,
            rope_offset,
            rope_base,
            rms_norm_epsilon,
        );

        let (_, q_rel) = max_abs_diff(&runtime, &fused.rotated_queries, &expected_queries);
        let (_, k_rel) = max_abs_diff(&runtime, &fused.rotated_keys, &expected_keys);
        let (v_abs, _) = max_abs_diff(&runtime, &fused.transposed_values, &expected_values);
        let (g_abs, _) = max_abs_diff(
            &runtime,
            fused.output_gate.as_ref().expect("interleaved output gate"),
            &expected_gate,
        );
        assert!(
            q_rel < tolerance && k_rel < tolerance,
            "q_rel={q_rel} k_rel={k_rel}"
        );
        assert_eq!(v_abs, 0.0, "transposed values must be bit-exact");
        assert_eq!(g_abs, 0.0, "packed output gate must be bit-exact");
    }
}

#[test]
#[file_serial]
fn should_reject_ineligible_fused_qkv_norm_rope_gate_inputs() {
    let runtime = test_runtime();
    let kernels =
        FusedNormRopeAndGateKernels::declare(&runtime, 1e-6_f32, 10_000_000.0).expect("declare");
    let (query_heads, kv_heads, head_dim) = (4_i32, 2_i32, 64_i32);
    let required_cols = (2 * query_heads + 2 * kv_heads) * head_dim;
    let q_weight = runtime.ones(&[head_dim], MlxDtype::BFloat16).expect("qw");
    let k_weight = runtime.ones(&[head_dim], MlxDtype::BFloat16).expect("kw");

    let make_req =
        |combined_qkv, q_norm, k_norm, offsets, cast_back, gate_layout| FusedQkvNormRopeRequest {
            combined_qkv,
            query_heads,
            kv_heads,
            head_dim,
            query_norm_weight: q_norm,
            key_norm_weight: k_norm,
            token_position_offsets: offsets,
            rotary_dimension: 64,
            rope_offset_tokens: 0,
            cast_back_to_input_dtype: cast_back,
            gate_layout,
        };
    let narrow = runtime
        .zeros(&[1, 4, required_cols - 1], MlxDtype::BFloat16)
        .expect("narrow");
    assert!(
        kernels
            .try_fused_qkv_norm_rope_gate(
                &runtime,
                &make_req(
                    &narrow,
                    &q_weight,
                    &k_weight,
                    None,
                    true,
                    FusedQkvGateLayout::Interleaved,
                ),
            )
            .expect("narrow")
            .is_none()
    );
    let valid = runtime
        .zeros(&[1, 4, required_cols], MlxDtype::BFloat16)
        .expect("valid");
    let wrong_positions = runtime.array_from_i32(&[0, 1], &[2]).expect("bad pos");
    assert!(
        kernels
            .try_fused_qkv_norm_rope_gate(
                &runtime,
                &make_req(
                    &valid,
                    &q_weight,
                    &k_weight,
                    Some(&wrong_positions),
                    true,
                    FusedQkvGateLayout::Interleaved,
                ),
            )
            .expect("wrong pos")
            .is_none()
    );
    let f32_weight = runtime.ones(&[head_dim], MlxDtype::Float32).expect("f32w");
    assert!(
        kernels
            .try_fused_qkv_norm_rope_gate(
                &runtime,
                &make_req(
                    &valid,
                    &f32_weight,
                    &f32_weight,
                    None,
                    false,
                    FusedQkvGateLayout::Interleaved,
                ),
            )
            .expect("promotion guard")
            .is_none()
    );
    let qkv_prefix = (query_heads + 2 * kv_heads) * head_dim;
    for bad_offset in [
        0,
        qkv_prefix - 1,
        required_cols - query_heads * head_dim + 1,
    ] {
        assert!(
            kernels
                .try_fused_qkv_norm_rope_gate(
                    &runtime,
                    &make_req(
                        &valid,
                        &q_weight,
                        &k_weight,
                        None,
                        true,
                        FusedQkvGateLayout::DeinterleavedAtOffset(bad_offset),
                    ),
                )
                .expect("invalid deinterleaved offset")
                .is_none()
        );
    }
    let narrow_omitted = runtime
        .zeros(&[1, 4, qkv_prefix - 1], MlxDtype::BFloat16)
        .expect("narrow omitted");
    assert!(
        kernels
            .try_fused_qkv_norm_rope_gate(
                &runtime,
                &make_req(
                    &narrow_omitted,
                    &q_weight,
                    &k_weight,
                    None,
                    true,
                    FusedQkvGateLayout::OmittedForAsyncAneGate,
                ),
            )
            .expect("narrow omitted")
            .is_none()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_deinterleaved_and_omitted_gate_fused_qkv_norm_rope() {
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return;
    }
    let runtime = test_runtime();
    let rope_base = 10_000_000.0_f32;
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, rms_norm_epsilon, rope_base)
        .expect("declare kernels");
    let (query_heads, kv_heads, head_dim, rotary_dimension) = (16_i32, 2_i32, 256_i32, 64_i32);
    let (q_only_width, kv_width) = (query_heads * head_dim, kv_heads * head_dim);
    let gate_offset = q_only_width + 2 * kv_width + 640;
    let total_cols = gate_offset + q_only_width + 64;
    let (token_count, rope_offset) = (8_i32, 1_024_i32);

    let combined = runtime
        .random_normal(
            &[1, token_count, total_cols],
            MlxDtype::BFloat16,
            0.0,
            1.0,
            &runtime.random_key(3_687).expect("key"),
        )
        .expect("combined");
    let q_weight = runtime
        .random_normal(
            &[head_dim],
            MlxDtype::BFloat16,
            1.0,
            0.2,
            &runtime.random_key(3_688).expect("qn"),
        )
        .expect("qw");
    let k_weight = runtime
        .random_normal(
            &[head_dim],
            MlxDtype::BFloat16,
            1.0,
            0.2,
            &runtime.random_key(3_689).expect("kn"),
        )
        .expect("kw");

    let run_deinterleaved = |combined_qkv, gate_layout| {
        kernels
            .try_fused_qkv_norm_rope_gate(
                &runtime,
                &FusedQkvNormRopeRequest {
                    combined_qkv,
                    query_heads,
                    kv_heads,
                    head_dim,
                    query_norm_weight: &q_weight,
                    key_norm_weight: &k_weight,
                    token_position_offsets: None,
                    rotary_dimension,
                    rope_offset_tokens: rope_offset,
                    cast_back_to_input_dtype: true,
                    gate_layout,
                },
            )
            .expect("fused qkv")
            .expect("eligible")
    };
    let deinterleaved = run_deinterleaved(
        &combined,
        FusedQkvGateLayout::DeinterleavedAtOffset(gate_offset),
    );
    let prefix_only = runtime
        .slice(
            &combined,
            &[0, 0, 0],
            &[1, token_count, gate_offset],
            &[1, 1, 1],
        )
        .expect("prefix slice");
    let omitted = run_deinterleaved(&prefix_only, FusedQkvGateLayout::OmittedForAsyncAneGate);
    assert!(omitted.output_gate.is_none());

    let slice_cols = |start, end| {
        runtime
            .slice(
                &combined,
                &[0, 0, start],
                &[1, token_count, end],
                &[1, 1, 1],
            )
            .expect("slice")
    };
    let queries = runtime
        .reshape(
            &slice_cols(0, q_only_width),
            &[1, token_count, query_heads, head_dim],
        )
        .expect("q4");
    let keys = runtime
        .reshape(
            &slice_cols(q_only_width, q_only_width + kv_width),
            &[1, token_count, kv_heads, head_dim],
        )
        .expect("k4");
    let values = runtime
        .transpose_axes(
            &runtime
                .reshape(
                    &slice_cols(q_only_width + kv_width, q_only_width + 2 * kv_width),
                    &[1, token_count, kv_heads, head_dim],
                )
                .expect("v4"),
            &[0, 2, 1, 3],
        )
        .expect("vt");
    let expected_gate = slice_cols(gate_offset, gate_offset + q_only_width);
    let (expected_queries, expected_keys) = composed_qk_norm_rope(
        &runtime,
        &queries,
        &keys,
        &q_weight,
        &k_weight,
        None,
        rotary_dimension,
        rope_offset,
        rope_base,
        rms_norm_epsilon,
    );

    let (_, q_rel) = max_abs_diff(&runtime, &deinterleaved.rotated_queries, &expected_queries);
    let (_, k_rel) = max_abs_diff(&runtime, &deinterleaved.rotated_keys, &expected_keys);
    let (v_abs, _) = max_abs_diff(&runtime, &deinterleaved.transposed_values, &values);
    let (g_abs, _) = max_abs_diff(
        &runtime,
        deinterleaved
            .output_gate
            .as_ref()
            .expect("deinterleaved gate"),
        &expected_gate,
    );
    assert!(q_rel < 2.5e-2 && k_rel < 2.5e-2, "q={q_rel} k={k_rel}");
    assert_eq!(v_abs, 0.0);
    assert_eq!(g_abs, 0.0);

    // Omitted-gate ANE prefix mode must be bit-identical to DeinterleavedAtOffset on Q, K, V.
    assert_eq!(
        max_abs_diff(
            &runtime,
            &omitted.rotated_queries,
            &deinterleaved.rotated_queries
        )
        .0,
        0.0
    );
    assert_eq!(
        max_abs_diff(&runtime, &omitted.rotated_keys, &deinterleaved.rotated_keys).0,
        0.0
    );
    assert_eq!(
        max_abs_diff(
            &runtime,
            &omitted.transposed_values,
            &deinterleaved.transposed_values
        )
        .0,
        0.0
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_composed_gdn_rms_norm_gated_output_from_fused_across_multi_token_spans() {
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return;
    }
    let runtime = test_runtime();
    let rms_norm_epsilon = 1e-6_f32;
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, rms_norm_epsilon, 10_000_000.0)
        .expect("declare");
    let (value_heads, head_dim, gate_col_offset) = (32_i32, 128_i32, 8_192_i32);
    let gate_width = value_heads * head_dim;
    let total_cols = gate_col_offset + gate_width + 64;

    for (token_count, uses_sigmoid) in [(1_i32, true), (32_i32, true), (16_i32, false)] {
        let x_key = runtime.random_key(3_210 + token_count as u64).expect("xk");
        let c_key = runtime.random_key(3_211 + token_count as u64).expect("ck");
        let w_key = runtime.random_key(3_212).expect("wk");
        let recurrent = runtime
            .random_normal(
                &[1, token_count, value_heads, head_dim],
                MlxDtype::BFloat16,
                0.0,
                1.0,
                &x_key,
            )
            .expect("rec");
        let combined = runtime
            .random_normal(
                &[1, token_count, total_cols],
                MlxDtype::BFloat16,
                0.0,
                1.0,
                &c_key,
            )
            .expect("comb");
        let weight = runtime
            .random_normal(&[head_dim], MlxDtype::BFloat16, 1.0, 0.2, &w_key)
            .expect("w");

        let actual = kernels
            .try_rms_norm_gated_output_from_fused(
                &runtime,
                &recurrent,
                &combined,
                gate_col_offset,
                &weight,
                uses_sigmoid,
            )
            .expect("fused gate")
            .expect("eligible");

        let gate_slice = runtime
            .reshape(
                &runtime
                    .slice(
                        &combined,
                        &[0, 0, gate_col_offset],
                        &[1, token_count, gate_col_offset + gate_width],
                        &[1, 1, 1],
                    )
                    .expect("slice"),
                &[1, token_count, value_heads, head_dim],
            )
            .expect("reshape");
        let normed = runtime
            .rms_norm(&recurrent, &weight, rms_norm_epsilon)
            .expect("norm");
        let normed_f32 = runtime.astype(&normed, MlxDtype::Float32).expect("nf32");
        let gate_f32 = runtime
            .astype(&gate_slice, MlxDtype::Float32)
            .expect("gf32");
        let sig = runtime.sigmoid(&gate_f32).expect("sig");
        let activated = if uses_sigmoid {
            sig
        } else {
            runtime.multiply(&gate_f32, &sig).expect("silu")
        };
        let expected = runtime
            .reshape(
                &runtime
                    .astype(
                        &runtime.multiply(&normed_f32, &activated).expect("mul"),
                        MlxDtype::BFloat16,
                    )
                    .expect("bf16"),
                &[1, token_count, gate_width],
            )
            .expect("flat");
        let (_, rel) = max_abs_diff(&runtime, &actual, &expected);
        assert!(
            rel < 2e-2,
            "T={token_count} sigmoid={uses_sigmoid} rel={rel}"
        );
    }
}

#[test]
#[file_serial]
fn should_reject_invalid_fused_rms_norm_gated_output_offsets_and_overflows() {
    let runtime = test_runtime();
    let kernels = FusedNormRopeAndGateKernels::declare(&runtime, 1e-6, 10_000_000.0)
        .expect("declare kernels");
    let value_heads = 32_i32;
    let head_dim = 128_i32;
    let gate_width = value_heads * head_dim;
    let gate_column_offset = 8192_i32;
    let small_recurrent = runtime
        .zeros(&[1, 4, value_heads, head_dim], MlxDtype::BFloat16)
        .expect("recurrent");
    let narrow_combined = runtime
        .zeros(
            &[1, 4, gate_column_offset + gate_width - 1],
            MlxDtype::BFloat16,
        )
        .expect("narrow");
    let weight = runtime.ones(&[head_dim], MlxDtype::BFloat16).expect("w");
    for invalid_offset in [0_i32, -16, gate_column_offset, i32::MAX] {
        assert!(
            kernels
                .try_rms_norm_gated_output_from_fused(
                    &runtime,
                    &small_recurrent,
                    &narrow_combined,
                    invalid_offset,
                    &weight,
                    true,
                )
                .expect("invalid offset must return Ok(None)")
                .is_none()
        );
    }
}
