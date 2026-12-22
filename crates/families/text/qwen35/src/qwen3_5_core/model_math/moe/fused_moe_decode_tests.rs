//! Unit and GPU bit-exactness proof for the fused 1..16-row MoE decode kernels.

use super::uses_mlx_qmv_fast_layout;
use crate::qwen3_5_core::model_math::fused_moe_decode_plan::shared_expert_row_tile;

#[test]
fn should_select_exact_shared_expert_row_tile_for_all_decode_and_verify_widths() {
    assert_eq!(shared_expert_row_tile(-1), 1);
    assert_eq!(shared_expert_row_tile(0), 1);
    assert_eq!(shared_expert_row_tile(1), 1);
    assert_eq!(shared_expert_row_tile(2), 2);
    assert_eq!(shared_expert_row_tile(3), 3);
    assert_eq!(shared_expert_row_tile(4), 4);
    assert_eq!(shared_expert_row_tile(5), 1);
    assert_eq!(shared_expert_row_tile(6), 3);
    assert_eq!(shared_expert_row_tile(7), 1);
    assert_eq!(shared_expert_row_tile(8), 4);
    assert_eq!(shared_expert_row_tile(9), 3);
    assert_eq!(shared_expert_row_tile(10), 2);
    assert_eq!(shared_expert_row_tile(11), 1);
    assert_eq!(shared_expert_row_tile(12), 4);
    assert_eq!(shared_expert_row_tile(13), 1);
    assert_eq!(shared_expert_row_tile(14), 2);
    assert_eq!(shared_expert_row_tile(15), 3);
    assert_eq!(shared_expert_row_tile(16), 4);
}

fn assert_batched_moe_matches_single_row(
    runtime: &runtime_integration::MlxRuntime,
    kernels: &super::FusedMoeDecodeKernels,
    moe_weights: &super::Qwen3_5MoEFeedForwardWeights,
    views: &super::FusedMoeSingleExpertViews,
    row_count: i32,
) {
    use crate::qwen3_5_core::model_math::fused_moe_decode_proof::deterministic_bf16;

    let hidden_states =
        deterministic_bf16(runtime, &[1, row_count, 512], 509 + row_count as u32, 0.5).unwrap();
    let batched = kernels
        .forward_resident_layer(runtime, &hidden_states, moe_weights, views, 128, 8, true)
        .unwrap()
        .expect("batched forward applies");
    let batched_f32 = runtime
        .astype(&batched.output, mlx_bridge::MlxDtype::Float32)
        .unwrap();
    runtime.evaluate_arrays(&[&batched_f32]).unwrap();
    let batched_values = batched_f32.to_vec_f32().unwrap();
    for row_index in 0..row_count {
        let single_hidden = runtime
            .slice(
                &hidden_states,
                &[0, row_index, 0],
                &[1, row_index + 1, 512],
                &[1, 1, 1],
            )
            .unwrap();
        let single = kernels
            .forward_resident_layer(runtime, &single_hidden, moe_weights, views, 128, 8, true)
            .unwrap()
            .expect("single-row forward applies");
        let single_f32 = runtime
            .astype(&single.output, mlx_bridge::MlxDtype::Float32)
            .unwrap();
        runtime.evaluate_arrays(&[&single_f32]).unwrap();
        let row_start = (row_index as usize) * 512;
        let max_diff = batched_values[row_start..row_start + 512]
            .iter()
            .zip(single_f32.to_vec_f32().unwrap().iter())
            .map(|(batched_value, single_value)| (batched_value - single_value).abs())
            .fold(0.0_f32, f32::max);
        // `M = 1` uses `RPS = 4` in `down_combine` whereas `M > 1` uses
        // `RPS = 8` (and `gate_up_topk` vs `softmax_topk + gate_up`), allowing
        // small bf16 rounding differences well within `1e-2`.
        assert!(
            max_diff <= 1e-2,
            "row_count={row_count} row={row_index} max_diff={max_diff} exceeded tolerance"
        );
    }
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_single_row_fused_moe_across_tiled_fast_and_general_shared_down_widths_on_gpu() {
    use super::{FusedMoeDecodeKernels, build_single_expert_views};
    use crate::qwen3_5_core::model_math::fused_moe_decode_proof::{
        build_synthetic_moe_layer_for_tests,
        build_synthetic_moe_layer_with_intermediate_width_for_tests,
    };

    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap(),
    )
    .expect("MLX runtime initializes");
    let kernels = FusedMoeDecodeKernels::declare().unwrap();

    // `KS = 256` exercises `FAST_S = 1` main K-loop across tiled (`M = 2, 3, 4, 6, 8, 16`)
    // and odd inline fallback (`M = 5`) widths (#3174).
    let (fast_moe_weights, fast_gate, fast_up, fast_down) =
        build_synthetic_moe_layer_for_tests(&runtime).unwrap();
    let fast_views = build_single_expert_views(&runtime, &fast_gate, &fast_up, &fast_down)
        .unwrap()
        .expect("fast synthetic views build");
    for row_count in [2_i32, 3_i32, 4_i32, 5_i32, 6_i32, 8_i32, 16_i32] {
        assert_batched_moe_matches_single_row(
            &runtime,
            &kernels,
            &fast_moe_weights,
            &fast_views,
            row_count,
        );
    }

    // `KS = 384` exercises `FAST_S = 0` with two main K-loop iterations plus partial tail.
    let (general_moe_weights, general_gate, general_up, general_down) =
        build_synthetic_moe_layer_with_intermediate_width_for_tests(&runtime, 384).unwrap();
    let general_views =
        build_single_expert_views(&runtime, &general_gate, &general_up, &general_down)
            .unwrap()
            .expect("general synthetic views build");
    for row_count in [3_i32, 4_i32] {
        assert_batched_moe_matches_single_row(
            &runtime,
            &kernels,
            &general_moe_weights,
            &general_views,
            row_count,
        );
    }

    // Exercise Unsloth 4-bit's exact mixed quantization profile (4-bit gate/up,
    // 5-bit g64 down_proj, 8-bit shared) across 1, 3, 4, and 8 verify rows.
    let down_dense = crate::qwen3_5_core::model_math::fused_moe_decode_proof::deterministic_bf16(
        &runtime,
        &[128, 512, 512],
        719,
        0.2,
    )
    .unwrap();
    let (down_w, down_s, down_b) = runtime.quantize_affine(&down_dense, 64, 5).unwrap();
    let five_bit_down =
        crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights::Quantized {
            packed_weight: down_w,
            quantization_scales: down_s,
            quantization_biases: down_b,
            quantization_group_size: 64,
            quantization_bits: 5,
        };
    let (moe_weights_512, gate_512, up_512, _) =
        build_synthetic_moe_layer_with_intermediate_width_for_tests(&runtime, 512).unwrap();
    let mixed_5bit_views = build_single_expert_views(&runtime, &gate_512, &up_512, &five_bit_down)
        .unwrap()
        .expect("mixed 4/4/5 synthetic views build");
    for row_count in [3_i32, 4_i32, 8_i32] {
        assert_batched_moe_matches_single_row(
            &runtime,
            &kernels,
            &moe_weights_512,
            &mixed_5bit_views,
            row_count,
        );
    }
}

#[test]
fn should_classify_mlx_qmv_fast_layout_for_qwen4_and_flash_next_shapes() {
    // Qwen4-35B-A3B: K=2048, NI=512, 4-bit g64 routed & 8-bit g128 shared -> fast
    assert!(uses_mlx_qmv_fast_layout(2048, 512, 4, true));
    assert!(uses_mlx_qmv_fast_layout(512, 2048, 4, true));
    assert!(uses_mlx_qmv_fast_layout(2048, 512, 8, false));
    assert!(uses_mlx_qmv_fast_layout(2048, 1, 8, false));
    // Flash-Next: K=640 for down_proj is not divisible by 512 (4-bit) or 256 (8-bit) -> general qmv
    assert!(uses_mlx_qmv_fast_layout(2560, 640, 4, true));
    assert!(!uses_mlx_qmv_fast_layout(640, 2560, 4, true));
    // Boundary: gathered requires N % 8 == 0, non-gathered allows N = 1; invalid bits return false
    assert!(!uses_mlx_qmv_fast_layout(2048, 4, 4, true));
    assert!(uses_mlx_qmv_fast_layout(2048, 4, 4, false));
    assert!(uses_mlx_qmv_fast_layout(2048, 8, 3, true));
    assert!(uses_mlx_qmv_fast_layout(2048, 8, 5, true));
    assert!(uses_mlx_qmv_fast_layout(2048, 8, 6, true));
    assert!(!uses_mlx_qmv_fast_layout(2048, 8, 0, true));
    assert!(!uses_mlx_qmv_fast_layout(0, 8, 4, true));
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_prove_fused_moe_decode_matches_composed_on_gpu() {
    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap(),
    )
    .expect("MLX runtime initializes");
    let result =
        crate::qwen3_5_core::model_math::fused_moe_decode_proof::proven_fused_moe_decode_kernels(
            &runtime,
        )
        .expect("proof runs without runtime error");
    assert!(result.is_some(), "fused MoE decode proof must pass on GPU");
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_precomputed_slots_and_reject_invalid_geometry_on_gpu() {
    use super::{FusedMoeDecodeKernels, build_single_expert_views};
    use crate::qwen3_5_core::model_math::fused_moe_decode_proof::{
        build_synthetic_moe_layer_for_tests, deterministic_bf16,
    };

    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap(),
    )
    .expect("MLX runtime initializes");
    let kernels = FusedMoeDecodeKernels::declare().unwrap();
    let (moe_weights, routed_gate, routed_up, routed_down) =
        build_synthetic_moe_layer_for_tests(&runtime).unwrap();
    let views = build_single_expert_views(&runtime, &routed_gate, &routed_up, &routed_down)
        .unwrap()
        .expect("synthetic views build");

    let hidden_states = deterministic_bf16(&runtime, &[1, 2, 512], 307, 0.5).unwrap();
    let resident = kernels
        .forward_resident_layer(&runtime, &hidden_states, &moe_weights, &views, 128, 8, true)
        .unwrap()
        .expect("resident forward applies");
    let precomputed = kernels
        .forward_from_precomputed_slots(
            &runtime,
            &hidden_states,
            &moe_weights,
            &views,
            &resident.selected_indices,
            &resident.selected_scores,
            8,
        )
        .unwrap()
        .expect("precomputed slot forward applies");
    let resident_float32 = runtime
        .astype(&resident.output, mlx_bridge::MlxDtype::Float32)
        .unwrap();
    let precomputed_float32 = runtime
        .astype(&precomputed, mlx_bridge::MlxDtype::Float32)
        .unwrap();
    runtime
        .evaluate_arrays(&[&resident_float32, &precomputed_float32])
        .unwrap();
    assert_eq!(
        resident_float32.to_vec_f32().unwrap(),
        precomputed_float32.to_vec_f32().unwrap(),
        "precomputed-slot path must match folded-top-k path bit for bit"
    );

    // Negative cases: unsupported top_k, non-128-multiple expert_count, >16 rows.
    assert!(
        kernels
            .forward_resident_layer(&runtime, &hidden_states, &moe_weights, &views, 128, 4, true)
            .unwrap()
            .is_none()
    );
    assert!(
        kernels
            .forward_resident_layer(&runtime, &hidden_states, &moe_weights, &views, 64, 8, true)
            .unwrap()
            .is_none()
    );
    let oversized_hidden = deterministic_bf16(&runtime, &[1, 17, 512], 311, 0.5).unwrap();
    assert!(
        kernels
            .forward_resident_layer(
                &runtime,
                &oversized_hidden,
                &moe_weights,
                &views,
                128,
                8,
                true
            )
            .unwrap()
            .is_none()
    );
}

fn synthetic_quantized_projection(
    runtime: &runtime_integration::MlxRuntime,
    shape: &[i32],
    bits: i32,
    group_size: i32,
) -> crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights {
    use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
    use mlx_bridge::MlxDtype;

    let weight_count: usize = shape.iter().map(|&dim| dim as usize).product();
    let scales_shape = [shape[0], shape[1], 2];
    let scales_slice: &[i32] = if shape.len() == 3 {
        &scales_shape
    } else {
        shape
    };
    let scales_count: usize = scales_slice.iter().map(|&dim| dim as usize).product();
    let packed_weight = runtime
        .array_from_u32(&vec![0u32; weight_count], shape)
        .unwrap();
    let scales_f32 = runtime
        .array_from_f32(&vec![1.0f32; scales_count], scales_slice)
        .unwrap();
    let biases_f32 = runtime
        .array_from_f32(&vec![0.0f32; scales_count], scales_slice)
        .unwrap();
    Qwen3_5AffineWeights::Quantized {
        packed_weight,
        quantization_scales: runtime.astype(&scales_f32, MlxDtype::BFloat16).unwrap(),
        quantization_biases: runtime.astype(&biases_f32, MlxDtype::BFloat16).unwrap(),
        quantization_group_size: group_size,
        quantization_bits: bits,
    }
}

#[test]
#[serial_test::file_serial]
fn should_validate_and_batch_evaluate_single_expert_views_for_supported_and_invalid_inputs() {
    use super::build_single_expert_views;
    use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;

    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap(),
    )
    .expect("MLX runtime initializes");

    // Boundary & positive: 1-expert 3D quantized projections build contiguous views.
    let single_expert_gate = synthetic_quantized_projection(&runtime, &[1, 8, 16], 4, 64);
    let single_expert_up = synthetic_quantized_projection(&runtime, &[1, 8, 16], 4, 64);
    let single_expert_down = synthetic_quantized_projection(&runtime, &[1, 8, 16], 4, 64);
    let built_views = build_single_expert_views(
        &runtime,
        &single_expert_gate,
        &single_expert_up,
        &single_expert_down,
    )
    .unwrap()
    .expect("1-expert 3D quantized stack must produce single-expert views");
    assert_eq!(built_views.gate.expert_count, 1);
    assert_eq!(built_views.gate.output_rows, 8);
    assert!(built_views.gate.packed_weight.is_row_contiguous().unwrap());

    // Negative: unquantized, 2D quantized, unsupported bits, unsupported group size.
    let invalid_gate_cases = [
        Qwen3_5AffineWeights::Unquantized {
            weight: runtime
                .array_from_f32(&vec![0.0f32; 64], &[1, 8, 8])
                .unwrap(),
        },
        synthetic_quantized_projection(&runtime, &[8, 16], 4, 64),
        synthetic_quantized_projection(&runtime, &[2, 8, 16], 2, 64),
        synthetic_quantized_projection(&runtime, &[2, 8, 16], 4, 16),
    ];
    for invalid_gate in &invalid_gate_cases {
        assert!(
            build_single_expert_views(
                &runtime,
                invalid_gate,
                &single_expert_up,
                &single_expert_down
            )
            .unwrap()
            .is_none()
        );
    }
}

fn build_mixed_five_bit_down_layer(
    runtime: &runtime_integration::MlxRuntime,
    intermediate_width: i32,
) -> (
    super::Qwen3_5MoEFeedForwardWeights,
    crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights,
    crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights,
    crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights,
    super::FusedMoeSingleExpertViews,
) {
    use super::build_single_expert_views;
    use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
    use crate::qwen3_5_core::model_math::fused_moe_decode_proof::{
        build_synthetic_moe_layer_with_intermediate_width_for_tests, deterministic_bf16,
    };

    let (moe_weights, routed_gate, routed_up, _) =
        build_synthetic_moe_layer_with_intermediate_width_for_tests(runtime, intermediate_width)
            .unwrap();
    let down_dense =
        deterministic_bf16(runtime, &[128, 512, intermediate_width], 733, 0.2).unwrap();
    let (packed_weight, quantization_scales, quantization_biases) =
        runtime.quantize_affine(&down_dense, 64, 5).unwrap();
    let five_bit_down = Qwen3_5AffineWeights::Quantized {
        packed_weight,
        quantization_scales,
        quantization_biases,
        quantization_group_size: 64,
        quantization_bits: 5,
    };
    let views = build_single_expert_views(runtime, &routed_gate, &routed_up, &five_bit_down)
        .unwrap()
        .expect("mixed 4/4/5 single-expert views build");
    (moe_weights, routed_gate, routed_up, five_bit_down, views)
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_mlx_composed_reference_for_mixed_5bit_down_fast_and_general_on_gpu() {
    use super::FusedMoeDecodeKernels;
    use crate::qwen3_5_core::model_math::fused_moe_decode_proof::{
        deterministic_bf16, maximum_bf16_absolute_difference, run_composed_reference_for_tests,
    };

    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap(),
    )
    .expect("MLX runtime initializes");
    let kernels = FusedMoeDecodeKernels::declare().unwrap();

    // `NI = 512` exercises `FAST_R = 1` (`astro_qdot_fixed<5, 16>` 16-bit loads);
    // `NI = 384` exercises `FAST_R = 0` (`astro_qdot_fixed<5, 8>` + `astro_qdot_n<5>` tail).
    for (intermediate_width, row_counts) in [(512_i32, &[1_i32, 4, 8][..]), (384_i32, &[1_i32, 4])]
    {
        let (moe_weights, routed_gate, routed_up, five_bit_down, views) =
            build_mixed_five_bit_down_layer(&runtime, intermediate_width);
        for &row_count in row_counts {
            let hidden =
                deterministic_bf16(&runtime, &[1, row_count, 512], 809 + row_count as u32, 0.5)
                    .unwrap();
            let fused = kernels
                .forward_resident_layer(&runtime, &hidden, &moe_weights, &views, 128, 8, true)
                .unwrap()
                .expect("5-bit mixed forward applies");
            let composed = run_composed_reference_for_tests(
                &runtime,
                &hidden,
                &moe_weights,
                &routed_gate,
                &routed_up,
                &five_bit_down,
            )
            .unwrap();
            let max_diff =
                maximum_bf16_absolute_difference(&runtime, &fused.output, &composed).unwrap();
            assert!(
                max_diff <= 5e-4,
                "5-bit mixed NI={intermediate_width} M={row_count} max_diff={max_diff} vs MLX composed"
            );
        }
    }
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_mlx_routing_on_ties_and_single_lane_top3_refill_on_gpu() {
    use super::{FusedMoeDecodeKernels, build_single_expert_views};
    use crate::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoERouterGateWeights;
    use crate::qwen3_5_core::model_math::fused_moe_decode_proof::{
        build_synthetic_moe_layer_for_tests, maximum_bf16_absolute_difference,
        run_composed_reference_for_tests,
    };

    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap(),
    )
    .expect("MLX runtime initializes");
    let kernels = FusedMoeDecodeKernels::declare().unwrap();
    let (mut moe_weights, routed_gate, routed_up, routed_down) =
        build_synthetic_moe_layer_for_tests(&runtime).unwrap();
    // Place all top-4 experts in lane 0 (`0, 1, 2, 3`, triggering `top3` refill)
    // plus an exact tie across experts `4..12` to verify tie-break parity.
    let mut router_rows = vec![0.0_f32; 128 * 512];
    for (expert, logit) in [(0usize, 5.0_f32), (1, 4.5), (2, 4.0), (3, 3.5)] {
        router_rows[expert * 512] = logit;
    }
    for expert in 4..12usize {
        router_rows[expert * 512] = 2.0_f32;
    }
    let router_f32 = runtime.array_from_f32(&router_rows, &[128, 512]).unwrap();
    moe_weights.router_projection = Qwen3_5MoERouterGateWeights::Unquantized(
        runtime
            .astype(&router_f32, mlx_bridge::MlxDtype::BFloat16)
            .unwrap(),
    );
    let views = build_single_expert_views(&runtime, &routed_gate, &routed_up, &routed_down)
        .unwrap()
        .expect("views build");
    let mut hidden_values = vec![0.0_f32; 4 * 512];
    for row in 0..4usize {
        hidden_values[row * 512] = 1.0_f32;
    }
    let hidden_f32 = runtime
        .array_from_f32(&hidden_values, &[1, 4, 512])
        .unwrap();
    let hidden = runtime
        .astype(&hidden_f32, mlx_bridge::MlxDtype::BFloat16)
        .unwrap();
    let fused = kernels
        .forward_resident_layer(&runtime, &hidden, &moe_weights, &views, 128, 8, true)
        .unwrap()
        .expect("tied/refill forward applies");
    let composed = run_composed_reference_for_tests(
        &runtime,
        &hidden,
        &moe_weights,
        &routed_gate,
        &routed_up,
        &routed_down,
    )
    .unwrap();
    let max_diff = maximum_bf16_absolute_difference(&runtime, &fused.output, &composed).unwrap();
    assert!(
        max_diff <= 5e-4,
        "router tie + single-lane top3 refill max_diff={max_diff} vs MLX composed"
    );
}
