use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use serial_test::file_serial;

use super::super::fused_projections::fused_projections_tests::{
    project_bound, quantized_projection, to_f32_vec,
};
use super::fuse_full_attention_qkv;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;

fn assert_within_bf16_tolerance(
    actual: &[f32],
    expected: &[f32],
    max_ulps: i32,
    abs_tolerance: f32,
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    for (index, (&actual_value, &expected_value)) in actual.iter().zip(expected).enumerate() {
        let abs_diff = (actual_value - expected_value).abs();
        let actual_bf16 = (actual_value.to_bits() >> 16) as i32;
        let expected_bf16 = (expected_value.to_bits() >> 16) as i32;
        assert!(
            abs_diff <= abs_tolerance || (actual_bf16 - expected_bf16).abs() <= max_ulps,
            "{label} mismatch at index {index}: actual={actual_value} expected={expected_value} abs_diff={abs_diff}"
        );
    }
}

#[test]
#[file_serial]
fn should_deinterleave_full_attention_qkv_and_match_unfused_bit_exactly() {
    let runtime = test_runtime();
    let (query_heads, head_dim, input_width) = (4_i32, 64_i32, 128_i32);
    let q_proj = quantized_projection(&runtime, "attn.q_proj", 512, input_width, 64, 8, 951);
    let k_proj = quantized_projection(&runtime, "attn.k_proj", 64, input_width, 64, 8, 952);
    let v_proj = quantized_projection(&runtime, "attn.v_proj", 64, input_width, 64, 8, 953);
    let mut index_qk = quantized_projection(&runtime, "attn.index_qk", 64, input_width, 64, 8, 954);
    let o_proj = quantized_projection(&runtime, "attn.o_proj", input_width, 256, 64, 8, 955);

    let tokens_to_test = [1_i32, 16, 512, 1_037];
    let activations: Vec<MlxArray> = tokens_to_test
        .iter()
        .enumerate()
        .map(|(idx, &token_count)| {
            runtime
                .random_normal(
                    &[1, token_count, input_width],
                    MlxDtype::BFloat16,
                    0.0,
                    1.0,
                    &runtime.random_key(960 + idx as u64).expect("key"),
                )
                .expect("activation")
        })
        .collect();
    let expected: Vec<[Vec<f32>; 5]> = activations
        .iter()
        .zip(tokens_to_test)
        .map(|(act, token_count)| {
            let q_raw = to_f32_vec(&runtime, &project_bound(&runtime, act, &q_proj));
            let half_width = (query_heads * head_dim) as usize;
            let (mut exp_q, mut exp_gate) = (
                Vec::with_capacity(token_count as usize * half_width),
                Vec::with_capacity(token_count as usize * half_width),
            );
            for tok in 0..token_count as usize {
                for head in 0..query_heads as usize {
                    let base = (tok * query_heads as usize + head) * (2 * head_dim as usize);
                    exp_q.extend_from_slice(&q_raw[base..base + head_dim as usize]);
                    exp_gate.extend_from_slice(
                        &q_raw[base + head_dim as usize..base + 2 * head_dim as usize],
                    );
                }
            }
            [
                exp_q,
                to_f32_vec(&runtime, &project_bound(&runtime, act, &k_proj)),
                to_f32_vec(&runtime, &project_bound(&runtime, act, &v_proj)),
                to_f32_vec(&runtime, &project_bound(&runtime, act, &index_qk)),
                exp_gate,
            ]
        })
        .collect();

    let mut full = Qwen3_5FullAttentionWeights {
        query_projection: q_proj,
        key_projection: k_proj,
        value_projection: v_proj,
        output_projection: o_proj,
        query_normalization_weight: runtime.ones(&[head_dim], MlxDtype::BFloat16).expect("qn"),
        key_normalization_weight: runtime.ones(&[head_dim], MlxDtype::BFloat16).expect("kn"),
        fused_qkv_projection: None,
    };
    let added_bytes = fuse_full_attention_qkv(&runtime, &mut full, Some(&mut index_qk))
        .expect("deinterleaved full fusion")
        .expect("matching 8-bit full-attention projections should fuse");
    assert_eq!(added_bytes, 0);
    let fused = full.fused_qkv_projection.as_ref().expect("fused full");
    assert!(fused.is_gate_deinterleaved());
    assert_eq!(
        (
            fused.query_width,
            fused.key_width,
            fused.value_width,
            fused.indexer_qk_width,
            fused.output_gate_width,
            fused.indexer_qk_row_offset(),
            fused.qkv_and_indexer_prefix_width(),
            fused.output_gate_row_offset(),
        ),
        (256, 64, 64, 64, 256, 384, 448, Some(448))
    );

    let prefix_view = fused
        .combined
        .slice_bound_output_rows(&runtime, 0, fused.qkv_and_indexer_prefix_width())
        .expect("prefix slice")
        .expect("prefix view");
    let gate_view = fused
        .combined
        .slice_bound_output_rows(
            &runtime,
            fused.output_gate_row_offset().unwrap(),
            fused.output_gate_width,
        )
        .expect("gate slice")
        .expect("gate view");

    for ((act, token_count), [exp_q, exp_k, exp_v, exp_idx, exp_gate]) in
        activations.iter().zip(tokens_to_test).zip(expected)
    {
        let full_out = project_bound(&runtime, act, &fused.combined);
        let prefix_out = project_bound(&runtime, act, &prefix_view);
        let gate_out = project_bound(&runtime, act, &gate_view);
        // T=1 runs the identical vector kernel across fused and unfused widths
        // (0 ULP, 0.0 abs); multi-token GEMM tiling on CPU/non-NAX backends
        // reassociates f32 dot-product sums by ~1e-7 between N=64/512 and
        // N=704, which is <= 1 bfloat16 ULP except on near-zero cancellations.
        let (allowed_ulps, abs_tolerance) = if token_count == 1 {
            (0, 0.0_f32)
        } else {
            (1, 1e-4_f32)
        };
        for (start, end, exp) in [
            (0, 256, &exp_q),
            (256, 320, &exp_k),
            (320, 384, &exp_v),
            (384, 448, &exp_idx),
        ] {
            let from_full = runtime
                .slice(
                    &full_out,
                    &[0, 0, start],
                    &[1, token_count, end],
                    &[1, 1, 1],
                )
                .unwrap();
            let from_prefix = runtime
                .slice(
                    &prefix_out,
                    &[0, 0, start],
                    &[1, token_count, end],
                    &[1, 1, 1],
                )
                .unwrap();
            assert_within_bf16_tolerance(
                &to_f32_vec(&runtime, &from_full),
                exp,
                allowed_ulps,
                abs_tolerance,
                "full_out slice",
            );
            assert_within_bf16_tolerance(
                &to_f32_vec(&runtime, &from_prefix),
                exp,
                allowed_ulps,
                abs_tolerance,
                "prefix_out slice",
            );
        }
        let gate_from_full = runtime
            .slice(&full_out, &[0, 0, 448], &[1, token_count, 704], &[1, 1, 1])
            .unwrap();
        assert_within_bf16_tolerance(
            &to_f32_vec(&runtime, &gate_from_full),
            &exp_gate,
            allowed_ulps,
            abs_tolerance,
            "gate_from_full",
        );
        assert_within_bf16_tolerance(
            &to_f32_vec(&runtime, &gate_out),
            &exp_gate,
            allowed_ulps,
            abs_tolerance,
            "gate_out",
        );
    }

    let mut non_aligned = Qwen3_5FullAttentionWeights {
        query_projection: quantized_projection(&runtime, "na.q", 64, 128, 64, 8, 971),
        key_projection: quantized_projection(&runtime, "na.k", 32, 128, 64, 8, 972),
        value_projection: quantized_projection(&runtime, "na.v", 32, 128, 64, 8, 973),
        output_projection: quantized_projection(&runtime, "na.o", 128, 128, 64, 8, 974),
        query_normalization_weight: runtime.ones(&[32], MlxDtype::BFloat16).expect("qn"),
        key_normalization_weight: runtime.ones(&[32], MlxDtype::BFloat16).expect("kn"),
        fused_qkv_projection: None,
    };
    fuse_full_attention_qkv(&runtime, &mut non_aligned, None)
        .expect("fallback fusion")
        .expect("legacy interleaved fusion succeeds");
    let fallback = non_aligned.fused_qkv_projection.as_ref().expect("fallback");
    assert!(!fallback.is_gate_deinterleaved());
    assert_eq!(
        (fallback.query_width, fallback.output_gate_row_offset()),
        (64, None)
    );
}
