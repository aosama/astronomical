//! GPU exactness contract tests for the Inkling-2 grouped NVFP4 & MXFP8 MoE
//! kernels (`astro_family_inkling2_moe_expert_tiles`,
//! `astro_family_inkling2_grouped_fp_gate_up_swiglu`,
//! `astro_family_inkling2_grouped_fp_down`, and
//! `astro_family_inkling2_moe_weighted_sum`) against MLX `GatherQMM` + composed
//! `softcapped_swiglu` + float32 weighted sum.

#![cfg(target_os = "macos")]

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, gather_packed_expert_matmul};
use serial_test::file_serial;

use crate::network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests::test_mlx_runtime;
use crate::network::experts::expert_mixture::softcapped_swiglu_composed;
use crate::network::experts::expert_page::ExpertPage;
use crate::network::experts::grouped_fp_moe_kernels::try_grouped_fp_routed_expert_mixture;
use crate::network::experts::packed_experts::PackedExperts;
use crate::network::precision::{narrowed, widened};
use crate::pack::ExpertRouting;

fn deterministic_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

fn deterministic_u32(len: usize, seed: u64) -> Vec<u32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((state >> 32) as u32);
    }
    out
}

fn deterministic_u8_scales(len: usize, seed: u64, is_nvfp4: bool) -> Vec<u8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let byte = if is_nvfp4 {
            // Valid positive fp8_e4m3 values around 0.25..4.0 (avoid NaN 0x7F).
            (0x28 + (((state >> 40) as u8) % 0x20)) & 0x7E
        } else {
            // Valid fp8_e8m0 exponents around 2^-4..2^1 (123..128).
            123 + (((state >> 40) as u8) % 6)
        };
        out.push(byte);
    }
    out
}

fn make_synthetic_packed_experts(
    runtime: &MlxRuntime,
    expert_count: i32,
    out_rows: i32,
    in_cols: i32,
    is_nvfp4: bool,
    seed: u64,
    with_one_expert_views: bool,
) -> PackedExperts {
    let (bits, group_size, is_nvfp4) = if is_nvfp4 {
        (4, 16, true)
    } else {
        (8, 32, false)
    };
    let k_groups = in_cols / group_size;
    let k_words = k_groups
        * if bits == 4 {
            group_size / 8
        } else {
            group_size / 4
        };
    let mut w_data = deterministic_u32((expert_count * out_rows * k_words) as usize, seed);
    if !is_nvfp4 {
        // Mask out fp8_e4m3 NaN bit patterns (`0x7F` / `0xFF`) from random bytes.
        for word in &mut w_data {
            *word &= 0xFEFE_FEFE;
        }
    }
    let w_u32 = runtime
        .array_from_u32(&w_data, &[expert_count, out_rows, k_words])
        .expect("packed weights");
    let s_data: Vec<u32> = deterministic_u8_scales(
        (expert_count * out_rows * k_groups) as usize,
        seed + 1,
        is_nvfp4,
    )
    .into_iter()
    .map(u32::from)
    .collect();
    let s_u8 = runtime
        .astype(
            &runtime
                .array_from_u32(&s_data, &[expert_count, out_rows, k_groups])
                .expect("scales u32"),
            MlxDtype::UInt8,
        )
        .expect("scales u8");
    let per_expert_scale = if is_nvfp4 {
        let gs: Vec<f32> = (0..expert_count)
            .map(|e| 120.0 + (e as f32) * 15.0)
            .collect();
        Some(
            runtime
                .array_from_f32(&gs, &[expert_count])
                .expect("global scale"),
        )
    } else {
        None
    };
    let packed = PackedExperts::from_parts(
        runtime,
        w_u32,
        s_u8,
        per_expert_scale,
        with_one_expert_views,
    )
    .expect("packed experts");
    let mut to_eval = Vec::new();
    packed.append_arrays(&mut to_eval);
    packed.append_one_expert_views(&mut to_eval);
    runtime.evaluate_arrays(&to_eval).expect("eval packed");
    packed
}

fn reference_routed_mixture(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    table_rows: &MlxArray,
    expert_weights: &MlxArray,
    page: &ExpertPage,
    routing: &ExpertRouting,
) -> MlxArray {
    let token_count = token_rows.shape()[0];
    let hidden_size = token_rows.shape()[1];
    let top_k = table_rows.shape()[1];
    let pair_count = token_count * top_k;

    let flat_indices = runtime
        .reshape(table_rows, &[pair_count])
        .expect("flat idx");
    let tok_ids: Vec<i32> = (0..token_count)
        .flat_map(|t| std::iter::repeat_n(t, top_k as usize))
        .collect();
    let tok_arr = runtime
        .array_from_i32(&tok_ids, &[pair_count])
        .expect("tok ids");
    let gathered_x = runtime
        .expand_dims(
            &runtime.take_axis(token_rows, &tok_arr, 0).expect("take x"),
            1,
        )
        .expect("expand x");
    let gu = gather_packed_expert_matmul(
        runtime,
        &gathered_x,
        page.gate_and_up.stack(),
        &flat_indices,
        false,
    )
    .expect("ref gate_up");
    let activated = softcapped_swiglu_composed(runtime, &gu, routing).expect("ref swiglu");
    let down =
        gather_packed_expert_matmul(runtime, &activated, page.down.stack(), &flat_indices, false)
            .expect("ref down");
    let expert_outputs = runtime
        .reshape(&down, &[token_count, top_k, hidden_size])
        .expect("reshape down");
    let weighted = runtime
        .multiply(
            &widened(runtime, &expert_outputs).expect("widen"),
            &runtime.expand_dims(expert_weights, -1).expect("expand w"),
        )
        .expect("mul w");
    let sum = runtime.sum_axis(&weighted, -2, false).expect("sum");
    let narrowed_sum = narrowed(runtime, &sum, token_rows.dtype()).expect("narrow");
    runtime
        .reshape(&narrowed_sum, &[1, token_count, hidden_size])
        .expect("reshape out")
}

struct GroupedParityCase<'case> {
    label: &'case str,
    is_nvfp4: bool,
    token_count: i32,
    expert_count: i32,
    hidden_size: i32,
    intermediate_width: i32,
    route_ids: Vec<u32>,
    dtype: MlxDtype,
    with_one_expert_views: bool,
}

fn assert_grouped_outputs_close(
    runtime: &MlxRuntime,
    label: &str,
    dtype: MlxDtype,
    expected: &MlxArray,
    actual: &MlxArray,
) {
    assert_eq!(actual.shape(), expected.shape(), "{label}: shape mismatch");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}: dtype mismatch");
    let exp_vec = runtime
        .astype(expected, MlxDtype::Float32)
        .expect("widen exp")
        .to_vec_f32()
        .expect("exp vec");
    let act_vec = runtime
        .astype(actual, MlxDtype::Float32)
        .expect("widen act")
        .to_vec_f32()
        .expect("act vec");
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    for (idx, (&e, &a)) in exp_vec.iter().zip(&act_vec).enumerate() {
        assert!(
            a.is_finite(),
            "{label}: non-finite output at idx={idx} (actual={a}, expected={e})"
        );
        let diff = (e - a).abs();
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(diff / e.abs().max(1e-3));
    }
    let (rel_tol, abs_tol) = if dtype == MlxDtype::BFloat16 {
        (0.025, 0.08)
    } else {
        (0.005, 0.02)
    };
    assert!(
        max_abs <= abs_tol || max_rel <= rel_tol,
        "{label}: max_abs={max_abs:.6} max_rel={max_rel:.6}"
    );
}

fn assert_grouped_matches_reference(case: GroupedParityCase<'_>) {
    let runtime = test_mlx_runtime();
    let top_k = 8_i32;
    let routing = ExpertRouting {
        experts_per_token: top_k,
        route_scale: 1.0,
        gate_softcap: 7.0,
        up_softcap: 7.0,
    };
    let page = ExpertPage {
        gate_and_up: make_synthetic_packed_experts(
            &runtime,
            case.expert_count,
            case.intermediate_width * 2,
            case.hidden_size,
            case.is_nvfp4,
            101,
            case.with_one_expert_views,
        ),
        down: make_synthetic_packed_experts(
            &runtime,
            case.expert_count,
            case.hidden_size,
            case.intermediate_width,
            case.is_nvfp4,
            202,
            case.with_one_expert_views,
        ),
    };
    let x_vals = deterministic_f32((case.token_count * case.hidden_size) as usize, 303, 0.25);
    let token_rows = runtime
        .astype(
            &runtime
                .array_from_f32(&x_vals, &[case.token_count, case.hidden_size])
                .expect("x"),
            case.dtype,
        )
        .expect("cast x");
    let table_rows = runtime
        .array_from_u32(&case.route_ids, &[case.token_count, top_k])
        .expect("table_rows");
    let w_vals: Vec<f32> = (0..(case.token_count * top_k))
        .map(|i| 0.05 + ((i % 7) as f32) * 0.03)
        .collect();
    let expert_weights = runtime
        .array_from_f32(&w_vals, &[case.token_count, top_k])
        .expect("expert_weights");

    let expected = reference_routed_mixture(
        &runtime,
        &token_rows,
        &table_rows,
        &expert_weights,
        &page,
        &routing,
    );
    let actual = try_grouped_fp_routed_expert_mixture(
        &runtime,
        &token_rows,
        &table_rows,
        &expert_weights,
        &page,
        &routing,
    )
    .expect("grouped call")
    .expect("grouped kernel must activate");

    assert_grouped_outputs_close(&runtime, case.label, case.dtype, &expected, &actual);
}

#[test]
#[file_serial]
fn should_match_mlx_gather_qmm_across_nvfp4_mxfp8_tile_splits_and_single_expert_views() {
    // 1. NVFP4 T=1 (distinct experts, count=1 per tile) with 1-expert views.
    assert_grouped_matches_reference(GroupedParityCase {
        label: "nvfp4_t1_bf16",
        is_nvfp4: true,
        token_count: 1,
        expert_count: 16,
        hidden_size: 256,
        intermediate_width: 128,
        route_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
        dtype: MlxDtype::BFloat16,
        with_one_expert_views: true,
    });

    // 2. NVFP4 T=8 with mixed counts (1, 2, 3, 4, and >4 split across tiles!)
    let mut t8_routes = Vec::with_capacity(64);
    for t in 0..8_u32 {
        for s in 0..8_u32 {
            // Expert 0 gets all 8 tokens (2 full tiles of 4!); others spread across 1..15.
            t8_routes.push(if s == 0 { 0 } else { (t * 3 + s * 2) % 15 + 1 });
        }
    }
    assert_grouped_matches_reference(GroupedParityCase {
        label: "nvfp4_t8_mixed_and_split_bf16",
        is_nvfp4: true,
        token_count: 8,
        expert_count: 16,
        hidden_size: 256,
        intermediate_width: 128,
        route_ids: t8_routes,
        dtype: MlxDtype::BFloat16,
        with_one_expert_views: true,
    });

    // 3. MXFP8 T=7 (uneven token count) in BFloat16 without 1-expert views (streamed page path).
    let t7_routes: Vec<u32> = (0..56_u32).map(|i| (i * 5 + 1) % 12).collect();
    assert_grouped_matches_reference(GroupedParityCase {
        label: "mxfp8_t7_bf16",
        is_nvfp4: false,
        token_count: 7,
        expert_count: 12,
        hidden_size: 256,
        intermediate_width: 128,
        route_ids: t7_routes,
        dtype: MlxDtype::BFloat16,
        with_one_expert_views: false,
    });

    // 4. Edge case: T=24 ALL tokens hitting expert 0 (6 tiles of 4 on one expert!) in Float16.
    let all_same: Vec<u32> = (0..(24 * 8))
        .map(|i| if i % 8 == 0 { 0 } else { (i % 8) as u32 })
        .collect();
    assert_grouped_matches_reference(GroupedParityCase {
        label: "nvfp4_t24_all_hot_f16",
        is_nvfp4: true,
        token_count: 24,
        expert_count: 16,
        hidden_size: 128,
        intermediate_width: 64,
        route_ids: all_same,
        dtype: MlxDtype::Float16,
        with_one_expert_views: true,
    });
}
