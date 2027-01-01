use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    CHUNKWISE_GDN_NAX_MIN_TOKENS, GatedDeltaChunkwiseNaxKernels, GatedDeltaChunkwiseTier,
    arrays_agree_within, deterministic_f32, deterministic_l2_normalized_typed, deterministic_typed,
    deterministic_unit_f32, prove_gated_delta_chunkwise_nax_kernels,
};
use crate::gated_delta::gated_delta_inputs::GatedDeltaInputs;
use crate::gated_delta::gated_delta_sequence::{
    qwen3_5_gated_delta_kernel, qwen3_5_gated_delta_sequence,
};

fn test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(2 * 1_073_741_824, 256 * 1_048_576).expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

fn gpu_supports_chunkwise_gdn_nax(
    runtime: &MlxRuntime,
    chunkwise: &GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
    value_head_count: i32,
) -> bool {
    match prove_gated_delta_chunkwise_nax_kernels(runtime, chunkwise, sequential, value_head_count)
    {
        Ok(matched) => {
            assert!(
                matched,
                "chunkwise M5 NAX GDN (Hv={value_head_count}) must match sequential GDN"
            );
            true
        }
        Err(runtime_error) if runtime_error.to_string().contains("Unable to load kernel") => false,
        Err(runtime_error) => panic!("unexpected chunkwise NAX GDN proof error: {runtime_error}"),
    }
}

/// Exercises aligned (`T = 64`), 1-token tail (`T = 65`), odd multi-chunk tail (`T = 99`),
/// 2-chunk + 1-token tail (`T = 129`), and multi-batch (`B = 2, T = 128`) prefill shapes
/// orthogonally across `Hv in {16, 32, 48, 64}` in `BFloat16` and `Float16`.
fn assert_chunkwise_tier_matches_sequential(
    runtime: &MlxRuntime,
    chunkwise: &GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
    seed_offset: f32,
) {
    let orthogonal_cases = [
        (MlxDtype::BFloat16, 16_i32, 1_i32, 64_i32),
        (MlxDtype::Float16, 16, 1, 129),
        (MlxDtype::BFloat16, 32, 1, 65),
        (MlxDtype::Float16, 48, 1, 99),
        (MlxDtype::BFloat16, 64, 1, 129),
        (MlxDtype::Float16, 64, 2, 128),
    ];
    for shape_case in orthogonal_cases {
        assert_single_chunkwise_case_matches_sequential(
            runtime,
            chunkwise,
            sequential,
            seed_offset,
            shape_case,
        );
    }
}

fn assert_single_chunkwise_case_matches_sequential(
    runtime: &MlxRuntime,
    chunkwise: &GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
    seed_offset: f32,
    (activation_dtype, value_head_count, batch_size, token_count): (MlxDtype, i32, i32, i32),
) {
    let queries = deterministic_typed(
        runtime,
        &[batch_size, token_count, 16, 128],
        0.4 + seed_offset,
        0.25,
        activation_dtype,
    )
    .unwrap();
    let keys = deterministic_l2_normalized_typed(
        runtime,
        &[batch_size, token_count, 16, 128],
        1.3 + seed_offset,
        activation_dtype,
    )
    .unwrap();
    let values = deterministic_typed(
        runtime,
        &[batch_size, token_count, value_head_count, 128],
        2.2 + seed_offset,
        0.3,
        activation_dtype,
    )
    .unwrap();
    let decays = deterministic_unit_f32(
        runtime,
        &[batch_size, token_count, value_head_count],
        0.8 + seed_offset,
        true,
    )
    .unwrap();
    let update_rates = deterministic_unit_f32(
        runtime,
        &[batch_size, token_count, value_head_count],
        1.7 + seed_offset,
        false,
    )
    .unwrap();
    let state = deterministic_f32(
        runtime,
        &[batch_size, value_head_count, 128, 128],
        2.9 + seed_offset,
        0.15,
    )
    .unwrap();
    let inputs = GatedDeltaInputs {
        queries: &queries,
        keys: &keys,
        values: &values,
        decays: &decays,
        update_rates: &update_rates,
        recurrent_state: &state,
    };
    let (tier_out, tier_state) = chunkwise
        .run_unchecked_enabled(runtime, Some(sequential), &inputs)
        .expect("chunkwise tier runs")
        .expect("chunkwise tier accepts geometry");
    let (seq_out, seq_state) =
        qwen3_5_gated_delta_sequence(runtime, Some(sequential), &inputs).expect("sequential runs");
    let tier_out_f32 = runtime.astype(&tier_out, MlxDtype::Float32).unwrap();
    let seq_out_f32 = runtime.astype(&seq_out, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[&tier_out_f32, &seq_out_f32, &tier_state, &seq_state])
        .unwrap();
    assert!(
        arrays_agree_within(&tier_out_f32, &seq_out_f32, 2e-2).unwrap(),
        "chunkwise GDN outputs diverged at {activation_dtype:?} Hv={value_head_count} B={batch_size} T={token_count}"
    );
    assert!(
        arrays_agree_within(&tier_state, &seq_state, 2e-2).unwrap(),
        "chunkwise GDN final state diverged at {activation_dtype:?} Hv={value_head_count} B={batch_size} T={token_count}"
    );
}

fn assert_chunkwise_disabled_and_short_span_refusals(
    runtime: &MlxRuntime,
    chunkwise: &mut GatedDeltaChunkwiseNaxKernels,
    state: &mlx_bridge::MlxArray,
) {
    assert!(!chunkwise.is_enabled());
    let short_tokens = CHUNKWISE_GDN_NAX_MIN_TOKENS - 1;
    let queries = runtime
        .zeros(&[1, short_tokens, 16, 128], MlxDtype::BFloat16)
        .unwrap();
    let values = runtime
        .zeros(&[1, short_tokens, 32, 128], MlxDtype::BFloat16)
        .unwrap();
    let rates = runtime
        .zeros(&[1, short_tokens, 32], MlxDtype::Float32)
        .unwrap();
    let short_inputs = GatedDeltaInputs {
        queries: &queries,
        keys: &queries,
        values: &values,
        decays: &rates,
        update_rates: &rates,
        recurrent_state: state,
    };
    assert!(
        chunkwise
            .run_if_supported(runtime, None, &short_inputs)
            .unwrap()
            .is_none()
    );
    chunkwise.set_enabled(true);
    assert!(
        chunkwise
            .run_if_supported(runtime, None, &short_inputs)
            .unwrap()
            .is_none()
    );
}

fn assert_unsupported_head_geometry_returns_none(
    runtime: &MlxRuntime,
    chunkwise: &GatedDeltaChunkwiseNaxKernels,
    key_head_count: i32,
    value_head_count: i32,
) {
    let queries = runtime
        .zeros(&[1, 64, key_head_count, 128], MlxDtype::BFloat16)
        .unwrap();
    let values = runtime
        .zeros(&[1, 64, value_head_count, 128], MlxDtype::BFloat16)
        .unwrap();
    let rates = runtime
        .zeros(&[1, 64, value_head_count], MlxDtype::Float32)
        .unwrap();
    let recurrent_state = runtime
        .zeros(&[1, value_head_count, 128, 128], MlxDtype::Float32)
        .unwrap();
    assert!(
        chunkwise
            .run_if_supported(
                runtime,
                None,
                &GatedDeltaInputs {
                    queries: &queries,
                    keys: &queries,
                    values: &values,
                    decays: &rates,
                    update_rates: &rates,
                    recurrent_state: &recurrent_state,
                },
            )
            .unwrap()
            .is_none(),
        "Hk={key_head_count} Hv={value_head_count} must decline cleanly with Ok(None)"
    );
}

fn assert_chunkwise_contract_refusals(runtime: &MlxRuntime) {
    let mut chunkwise = GatedDeltaChunkwiseNaxKernels::declare().expect("chunkwise declares");
    let state = runtime
        .zeros(&[1, 32, 128, 128], MlxDtype::Float32)
        .unwrap();
    assert_chunkwise_disabled_and_short_span_refusals(runtime, &mut chunkwise, &state);

    // Valid GDN geometries outside chunkwise NAX's `Hk = 16, Hv in {16, 32, 48, 64}`
    // envelope must decline cleanly as `Ok(None)` so sequential GDN handles them.
    assert_unsupported_head_geometry_returns_none(runtime, &chunkwise, 8, 24);
    assert_unsupported_head_geometry_returns_none(runtime, &chunkwise, 16, 80);

    // Broken GDN invariant (`Hv = 24` not divisible by `Hk = 16`) must return `Err`.
    let valid_queries = runtime
        .zeros(&[1, 64, 16, 128], MlxDtype::BFloat16)
        .unwrap();
    let indivisible_hv_values = runtime
        .zeros(&[1, 64, 24, 128], MlxDtype::BFloat16)
        .unwrap();
    let indivisible_hv_rates = runtime.zeros(&[1, 64, 24], MlxDtype::Float32).unwrap();
    let indivisible_hv_state = runtime
        .zeros(&[1, 24, 128, 128], MlxDtype::Float32)
        .unwrap();
    assert!(
        chunkwise
            .run_if_supported(
                runtime,
                None,
                &GatedDeltaInputs {
                    queries: &valid_queries,
                    keys: &valid_queries,
                    values: &indivisible_hv_values,
                    decays: &indivisible_hv_rates,
                    update_rates: &indivisible_hv_rates,
                    recurrent_state: &indivisible_hv_state,
                },
            )
            .is_err()
    );

    let fp32_queries = runtime.zeros(&[1, 64, 16, 128], MlxDtype::Float32).unwrap();
    let fp32_values = runtime.zeros(&[1, 64, 32, 128], MlxDtype::Float32).unwrap();
    let aligned_rates = runtime.zeros(&[1, 64, 32], MlxDtype::Float32).unwrap();
    assert!(
        chunkwise
            .run_if_supported(
                runtime,
                None,
                &GatedDeltaInputs {
                    queries: &fp32_queries,
                    keys: &fp32_queries,
                    values: &fp32_values,
                    decays: &aligned_rates,
                    update_rates: &aligned_rates,
                    recurrent_state: &state,
                },
            )
            .unwrap()
            .is_none()
    );
}

fn assert_checkpoint_refusals(
    runtime: &MlxRuntime,
    chunkwise: &GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
    inputs: &GatedDeltaInputs<'_>,
    interval: i32,
) {
    assert!(
        chunkwise
            .run_with_boundary_checkpoints_if_supported(
                runtime,
                Some(sequential),
                inputs,
                &[100],
                100
            )
            .expect("unaligned declines cleanly")
            .is_none()
    );
    assert!(
        chunkwise
            .run_with_boundary_checkpoints_if_supported(
                runtime,
                Some(sequential),
                inputs,
                &[],
                interval
            )
            .is_err()
    );
}

#[allow(clippy::too_many_arguments)]
fn assert_chunkwise_boundary_checkpoints_match_continuous(
    runtime: &MlxRuntime,
    chunkwise: &GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
    activation_dtype: MlxDtype,
    value_head_count: i32,
    token_count: i32,
    boundaries: &[i32],
    interval: i32,
) {
    let queries = deterministic_typed(
        runtime,
        &[1, token_count, 16, 128],
        0.6,
        0.25,
        activation_dtype,
    )
    .unwrap();
    let keys = deterministic_l2_normalized_typed(
        runtime,
        &[1, token_count, 16, 128],
        1.4,
        activation_dtype,
    )
    .unwrap();
    let values = deterministic_typed(
        runtime,
        &[1, token_count, value_head_count, 128],
        2.3,
        0.3,
        activation_dtype,
    )
    .unwrap();
    let decays =
        deterministic_unit_f32(runtime, &[1, token_count, value_head_count], 0.9, true).unwrap();
    let update_rates =
        deterministic_unit_f32(runtime, &[1, token_count, value_head_count], 1.8, false).unwrap();
    let state = deterministic_f32(runtime, &[1, value_head_count, 128, 128], 3.0, 0.15).unwrap();
    let inputs = GatedDeltaInputs {
        queries: &queries,
        keys: &keys,
        values: &values,
        decays: &decays,
        update_rates: &update_rates,
        recurrent_state: &state,
    };
    let checkpointed = chunkwise
        .run_with_boundary_checkpoints_if_supported(
            runtime,
            Some(sequential),
            &inputs,
            boundaries,
            interval,
        )
        .unwrap()
        .unwrap();
    let (continuous_out, continuous_state) = chunkwise
        .run_if_supported(runtime, Some(sequential), &inputs)
        .unwrap()
        .unwrap();
    let checkpoint_out_f32 = runtime
        .astype(&checkpointed.sequence_outputs, MlxDtype::Float32)
        .unwrap();
    let continuous_out_f32 = runtime.astype(&continuous_out, MlxDtype::Float32).unwrap();
    runtime
        .evaluate_arrays(&[
            &checkpoint_out_f32,
            &continuous_out_f32,
            &checkpointed.next_recurrent_state,
            &continuous_state,
        ])
        .unwrap();
    assert_eq!(
        checkpoint_out_f32.to_vec_f32().unwrap(),
        continuous_out_f32.to_vec_f32().unwrap()
    );
    assert_eq!(
        checkpointed.next_recurrent_state.to_vec_f32().unwrap(),
        continuous_state.to_vec_f32().unwrap()
    );
    assert_eq!(
        checkpointed.recurrent_boundary_states.len(),
        boundaries.len()
    );
    assert_checkpoint_refusals(runtime, chunkwise, sequential, &inputs, interval);
}

fn assert_nax_tier_parity_and_checkpoints(
    runtime: &MlxRuntime,
    nax_kernels: &mut GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
) {
    if !gpu_supports_chunkwise_gdn_nax(runtime, nax_kernels, sequential, 16) {
        return;
    }
    for value_head_count in [32_i32, 48, 64] {
        assert!(
            prove_gated_delta_chunkwise_nax_kernels(
                runtime,
                nax_kernels,
                sequential,
                value_head_count
            )
            .expect("NAX Hv proof runs"),
            "chunkwise M5 NAX GDN (Hv={value_head_count}) must match sequential GDN"
        );
    }
    assert_chunkwise_tier_matches_sequential(runtime, nax_kernels, sequential, 0.0);
    nax_kernels.set_enabled(true);
    for (activation_dtype, value_head_count, token_count, boundaries, interval) in [
        (
            MlxDtype::BFloat16,
            16_i32,
            129_i32,
            &[64_i32, 128][..],
            64_i32,
        ),
        (MlxDtype::BFloat16, 32, 256, &[64, 128, 192][..], 64),
        (MlxDtype::Float16, 48, 270, &[128, 256][..], 128),
        (MlxDtype::Float16, 64, 195, &[64, 128, 192][..], 64),
    ] {
        assert_chunkwise_boundary_checkpoints_match_continuous(
            runtime,
            nax_kernels,
            sequential,
            activation_dtype,
            value_head_count,
            token_count,
            boundaries,
            interval,
        );
    }
}

fn assert_simdgroup_tier_parity_and_checkpoints(
    runtime: &MlxRuntime,
    simdgroup_kernels: &mut GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
) {
    assert_eq!(
        simdgroup_kernels.tier(),
        GatedDeltaChunkwiseTier::Metal3Simdgroup
    );
    assert_eq!(
        simdgroup_kernels.tier().kernel_use_id(),
        "gated_delta_chunkwise_simdgroup"
    );
    for value_head_count in [16_i32, 32, 48, 64] {
        assert!(
            prove_gated_delta_chunkwise_nax_kernels(
                runtime,
                simdgroup_kernels,
                sequential,
                value_head_count,
            )
            .expect("Metal 3 simdgroup proof runs"),
            "Metal 3 simdgroup chunkwise WY GDN (Hv={value_head_count}) must match sequential GDN"
        );
    }
    assert_chunkwise_tier_matches_sequential(runtime, simdgroup_kernels, sequential, 0.05);
    simdgroup_kernels.set_enabled(true);
    for (activation_dtype, value_head_count, token_count, boundaries) in [
        (MlxDtype::Float16, 16_i32, 129_i32, &[64_i32, 128][..]),
        (MlxDtype::BFloat16, 48, 270, &[64, 128, 192, 256][..]),
        (MlxDtype::BFloat16, 64, 195, &[64, 128, 192][..]),
    ] {
        assert_chunkwise_boundary_checkpoints_match_continuous(
            runtime,
            simdgroup_kernels,
            sequential,
            activation_dtype,
            value_head_count,
            token_count,
            boundaries,
            64,
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_sequential_gated_delta_across_nax_and_simdgroup_tiers_checkpoints_and_refusals() {
    let runtime = test_runtime();
    assert_chunkwise_contract_refusals(&runtime);

    let sequential = qwen3_5_gated_delta_kernel().expect("sequential declares");
    let mut nax_kernels = GatedDeltaChunkwiseNaxKernels::declare().expect("chunkwise declares");
    assert_nax_tier_parity_and_checkpoints(&runtime, &mut nax_kernels, &sequential);

    let mut simdgroup_kernels =
        GatedDeltaChunkwiseNaxKernels::declare_simdgroup().expect("simdgroup tier declares");
    assert_simdgroup_tier_parity_and_checkpoints(&runtime, &mut simdgroup_kernels, &sequential);
}
