//! Unit and GPU bit-exactness proof for the fused 1..16-row MoE decode kernels.

use super::uses_mlx_qmv_fast_layout;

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
    // Boundary: gathered requires N % 8 == 0, non-gathered allows N = 1
    assert!(!uses_mlx_qmv_fast_layout(2048, 4, 4, true));
    assert!(uses_mlx_qmv_fast_layout(2048, 4, 4, false));
}

#[test]
#[serial_test::file_serial]
fn should_prove_fused_moe_decode_matches_composed_on_gpu() {
    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1024 * 1024).unwrap(),
    )
    .expect("MLX runtime initializes");
    let result = super::super::fused_moe_decode_proof::proven_fused_moe_decode_kernels(&runtime)
        .expect("proof runs without runtime error");
    assert!(result.is_some(), "fused MoE decode proof must pass on GPU");
}

#[test]
#[serial_test::file_serial]
fn should_match_precomputed_slots_and_reject_invalid_geometry_on_gpu() {
    use super::super::fused_moe_decode_proof::{
        build_synthetic_moe_layer_for_tests, deterministic_bf16,
    };
    use super::{FusedMoeDecodeKernels, build_single_expert_views};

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
