//! GPU exactness contract tests for `astro_family_inkling2_relative_sink_sdpa_decode`,
//! `astro_family_inkling2_relative_sink_sdpa_prefill`, and
//! `astro_family_inkling2_relative_sink_sdpa_prefill_nax` against composed
//! `relative_scoring::attend_composed`.

#![cfg(target_os = "macos")]

use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::network::attention::relative_scoring::{AttentionQueries, attend_composed};
use crate::network::attention::relative_sink_sdpa_kernels::try_attend_relative_sink_sdpa;
use crate::request_memory::AttentionView;

pub(crate) fn test_mlx_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(2 * 1_073_741_824, 512 * 1_048_576).expect("limits"),
    )
    .expect("mlx runtime")
}

fn deterministic_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        values.push(unit * scale);
    }
    values
}

struct SdpaExactnessCase {
    label: &'static str,
    query_count: i32,
    key_count: i32,
    relative_extent: i32,
    visible_window: Option<i32>,
    query_positions: Vec<f32>,
    key_positions: Vec<f32>,
    dtype: MlxDtype,
}

fn build_cast_tensor(
    runtime: &MlxRuntime,
    values: &[f32],
    shape: &[i32],
    dtype: MlxDtype,
) -> mlx_bridge::MlxArray {
    runtime
        .astype(&runtime.array_from_f32(values, shape).expect("f32"), dtype)
        .expect("cast")
}

fn assert_matches_composed(case: &SdpaExactnessCase) {
    let runtime = test_mlx_runtime();
    let kv_heads = 2_i32;
    let q_heads = kv_heads * 3;
    let head_dim = 128_i32;

    let queries = build_cast_tensor(
        &runtime,
        &deterministic_f32((q_heads * case.query_count * head_dim) as usize, 11, 2.0),
        &[1, q_heads, case.query_count, head_dim],
        case.dtype,
    );
    let keys = build_cast_tensor(
        &runtime,
        &deterministic_f32((kv_heads * case.key_count * head_dim) as usize, 22, 2.0),
        &[1, kv_heads, case.key_count, head_dim],
        case.dtype,
    );
    let values = build_cast_tensor(
        &runtime,
        &deterministic_f32((kv_heads * case.key_count * head_dim) as usize, 33, 3.0),
        &[1, kv_heads, case.key_count, head_dim],
        case.dtype,
    );
    let distance_bias = build_cast_tensor(
        &runtime,
        &deterministic_f32(
            (case.query_count * q_heads * case.relative_extent) as usize,
            44,
            1.5,
        ),
        &[1, case.query_count, q_heads, case.relative_extent],
        case.dtype,
    );
    let sink_logits = build_cast_tensor(
        &runtime,
        &deterministic_f32((case.query_count * q_heads) as usize, 55, 2.5),
        &[1, case.query_count, q_heads],
        case.dtype,
    );
    let query_positions = runtime
        .array_from_f32(&case.query_positions, &[case.query_count])
        .expect("qpos");
    let key_positions = runtime
        .array_from_f32(&case.key_positions, &[case.key_count])
        .expect("kpos");
    let queries_spec = AttentionQueries {
        queries: &queries,
        distance_bias: &distance_bias,
        sink_logits: &sink_logits,
        query_positions: &query_positions,
        score_scale: (head_dim as f32).powf(-0.5),
        score_block_bytes: 256 * 1_048_576,
        visible_window_tokens: case.visible_window,
    };
    let view = AttentionView {
        keys,
        values,
        keys_slab: None,
        values_slab: None,
        key_positions,
        query_positions: query_positions.retain().expect("retain qpos"),
    };
    let expected = attend_composed(&runtime, &queries_spec, &view).expect("composed attend");
    let actual = try_attend_relative_sink_sdpa(&runtime, &queries_spec, &view)
        .expect("fused attend")
        .expect("fused kernel must activate for GQA=3 D=128");
    assert_arrays_within_tolerance(&runtime, case.label, &expected, &actual, case.dtype);
}

pub(crate) fn assert_arrays_within_tolerance(
    runtime: &MlxRuntime,
    label: &str,
    expected: &mlx_bridge::MlxArray,
    actual: &mlx_bridge::MlxArray,
    dtype: MlxDtype,
) {
    assert_eq!(actual.shape(), expected.shape(), "{label}: shape mismatch");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}: dtype mismatch");
    let expected_vec = runtime
        .astype(expected, MlxDtype::Float32)
        .expect("widen expected")
        .to_vec_f32()
        .expect("expected vec");
    let actual_vec = runtime
        .astype(actual, MlxDtype::Float32)
        .expect("widen actual")
        .to_vec_f32()
        .expect("actual vec");
    let mut max_diff = 0.0_f32;
    for (&e, &a) in expected_vec.iter().zip(&actual_vec) {
        assert!(a.is_finite(), "{label}: non-finite output");
        max_diff = max_diff.max((e - a).abs());
    }
    let tolerance = if dtype == MlxDtype::BFloat16 {
        0.03
    } else {
        0.005
    };
    assert!(
        max_diff <= tolerance,
        "{label}: max_abs_diff={max_diff:.6} exceeded tolerance {tolerance}"
    );
}

#[test]
#[file_serial]
fn should_match_composed_relative_sink_attention_across_decode_verify_and_prefill_shapes() {
    let mut wrapped_kpos: Vec<f32> = (40..64).map(|i| i as f32).collect();
    wrapped_kpos.extend((24..40).map(|i| i as f32));
    let cases = [
        SdpaExactnessCase {
            label: "decode_t1_whole_bf16",
            query_count: 1,
            key_count: 64,
            relative_extent: 16,
            visible_window: None,
            query_positions: vec![63.0],
            key_positions: (0..64).map(|i| i as f32).collect(),
            dtype: MlxDtype::BFloat16,
        },
        SdpaExactnessCase {
            label: "verify_t7_wrapped_sliding_bf16",
            query_count: 7,
            key_count: 40,
            relative_extent: 16,
            visible_window: Some(20),
            query_positions: (57..64).map(|i| i as f32).collect(),
            key_positions: wrapped_kpos,
            dtype: MlxDtype::BFloat16,
        },
        SdpaExactnessCase {
            label: "prefill_t37_whole_bf16",
            query_count: 37,
            key_count: 100,
            relative_extent: 32,
            visible_window: None,
            query_positions: (63..100).map(|i| i as f32).collect(),
            key_positions: (0..100).map(|i| i as f32).collect(),
            dtype: MlxDtype::BFloat16,
        },
        SdpaExactnessCase {
            label: "prefill_t64_sliding_f16",
            query_count: 64,
            key_count: 96,
            relative_extent: 24,
            visible_window: Some(32),
            query_positions: (32..96).map(|i| i as f32).collect(),
            key_positions: (0..96).map(|i| i as f32).collect(),
            dtype: MlxDtype::Float16,
        },
        SdpaExactnessCase {
            label: "edge_all_masked_sink_only",
            query_count: 1,
            key_count: 8,
            relative_extent: 8,
            visible_window: None,
            query_positions: vec![0.0],
            key_positions: (1..9).map(|i| i as f32).collect(),
            dtype: MlxDtype::BFloat16,
        },
    ];
    for case in &cases {
        assert_matches_composed(case);
    }
}

#[test]
#[file_serial]
fn should_match_composed_relative_sink_attention_with_overallocated_contiguous_kv_slabs() {
    let runtime = test_mlx_runtime();
    let kv_heads = 2_i32;
    let q_heads = kv_heads * 3;
    let head_dim = 128_i32;
    let key_count = 65_i32;
    let slab_capacity = 128_i32;
    let query_count = 8_i32;
    let rel_extent = 16_i32;
    let dtype = MlxDtype::BFloat16;

    let queries = build_cast_tensor(
        &runtime,
        &deterministic_f32((q_heads * query_count * head_dim) as usize, 101, 2.0),
        &[1, q_heads, query_count, head_dim],
        dtype,
    );
    let keys_slab = build_cast_tensor(
        &runtime,
        &deterministic_f32((kv_heads * slab_capacity * head_dim) as usize, 202, 2.0),
        &[1, kv_heads, slab_capacity, head_dim],
        dtype,
    );
    let values_slab = build_cast_tensor(
        &runtime,
        &deterministic_f32((kv_heads * slab_capacity * head_dim) as usize, 303, 3.0),
        &[1, kv_heads, slab_capacity, head_dim],
        dtype,
    );
    let keys_active = runtime
        .slice(
            &keys_slab,
            &[0, 0, 0, 0],
            &[1, kv_heads, key_count, head_dim],
            &[1, 1, 1, 1],
        )
        .expect("slice keys");
    let values_active = runtime
        .slice(
            &values_slab,
            &[0, 0, 0, 0],
            &[1, kv_heads, key_count, head_dim],
            &[1, 1, 1, 1],
        )
        .expect("slice values");
    let distance_bias = build_cast_tensor(
        &runtime,
        &deterministic_f32((query_count * q_heads * rel_extent) as usize, 404, 1.5),
        &[1, query_count, q_heads, rel_extent],
        dtype,
    );
    let sink_logits = build_cast_tensor(
        &runtime,
        &deterministic_f32((query_count * q_heads) as usize, 505, 2.5),
        &[1, query_count, q_heads],
        dtype,
    );
    let qpos_vals: Vec<f32> = (57..65).map(|i| i as f32).collect();
    let kpos_vals: Vec<f32> = (0..65).map(|i| i as f32).collect();
    let query_positions = runtime
        .array_from_f32(&qpos_vals, &[query_count])
        .expect("qpos");
    let key_positions = runtime
        .array_from_f32(&kpos_vals, &[key_count])
        .expect("kpos");
    let queries_spec = AttentionQueries {
        queries: &queries,
        distance_bias: &distance_bias,
        sink_logits: &sink_logits,
        query_positions: &query_positions,
        score_scale: (head_dim as f32).powf(-0.5),
        score_block_bytes: 256 * 1_048_576,
        visible_window_tokens: None,
    };
    let view = AttentionView {
        keys: keys_active,
        values: values_active,
        keys_slab: Some(keys_slab),
        values_slab: Some(values_slab),
        key_positions,
        query_positions: query_positions.retain().expect("retain qpos"),
    };
    let expected = attend_composed(&runtime, &queries_spec, &view).expect("composed attend");
    let actual = try_attend_relative_sink_sdpa(&runtime, &queries_spec, &view)
        .expect("fused attend")
        .expect("fused kernel must activate for over-allocated slab");
    assert_arrays_within_tolerance(&runtime, "overallocated_slab_t8", &expected, &actual, dtype);
}
