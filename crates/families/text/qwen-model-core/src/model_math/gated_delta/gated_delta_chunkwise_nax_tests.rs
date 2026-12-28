use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    CHUNKWISE_GDN_NAX_MIN_TOKENS, GatedDeltaChunkwiseNaxKernels, GatedDeltaChunkwiseTier,
    arrays_agree_within, deterministic_f32, deterministic_l2_normalized_typed, deterministic_typed,
    deterministic_unit_f32, prove_gated_delta_chunkwise_nax_kernels,
};
use crate::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::model_math::gated_delta_sequence::{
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

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_sequential_gated_delta_on_aligned_unaligned_and_long_prefill_spans() {
    let runtime = test_runtime();
    let chunkwise = GatedDeltaChunkwiseNaxKernels::declare().expect("chunkwise declares");
    let sequential = qwen3_5_gated_delta_kernel().expect("sequential declares");
    if !gpu_supports_chunkwise_gdn_nax(&runtime, &chunkwise, &sequential, 32) {
        return;
    }
    assert!(
        prove_gated_delta_chunkwise_nax_kernels(&runtime, &chunkwise, &sequential, 48)
            .expect("Hv=48 proof runs"),
        "chunkwise M5 NAX GDN (Hv=48) must match sequential GDN"
    );

    // Check boundary aligned (`T = 64`), 1-token tail (`T = 65`), odd tail (`T = 99`),
    // multi-batch (`B = 2, T = 128`), and full serving prefill (`T = 2,048`) with zero decays
    // across both bfloat16 and float16.
    for (activation_dtype, value_head_count) in
        [(MlxDtype::BFloat16, 32_i32), (MlxDtype::Float16, 48_i32)]
    {
        for (batch_size, token_count) in [(1_i32, 64_i32), (1, 65), (1, 99), (2, 128), (1, 2_048)] {
            let queries = deterministic_typed(
                &runtime,
                &[batch_size, token_count, 16, 128],
                0.4,
                0.25,
                activation_dtype,
            )
            .unwrap();
            let keys = deterministic_l2_normalized_typed(
                &runtime,
                &[batch_size, token_count, 16, 128],
                1.3,
                activation_dtype,
            )
            .unwrap();
            let values = deterministic_typed(
                &runtime,
                &[batch_size, token_count, value_head_count, 128],
                2.2,
                0.3,
                activation_dtype,
            )
            .unwrap();
            let decays = deterministic_unit_f32(
                &runtime,
                &[batch_size, token_count, value_head_count],
                0.8,
                true,
            )
            .unwrap();
            let update_rates = deterministic_unit_f32(
                &runtime,
                &[batch_size, token_count, value_head_count],
                1.7,
                false,
            )
            .unwrap();
            let state = deterministic_f32(
                &runtime,
                &[batch_size, value_head_count, 128, 128],
                2.9,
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
            let (nax_out, nax_state) = chunkwise
                .run_unchecked_enabled(&runtime, Some(&sequential), &inputs)
                .expect("chunkwise runs")
                .expect("chunkwise accepts geometry");
            let (seq_out, seq_state) =
                qwen3_5_gated_delta_sequence(&runtime, Some(&sequential), &inputs)
                    .expect("sequential runs");
            let nax_out_f32 = runtime.astype(&nax_out, MlxDtype::Float32).unwrap();
            let seq_out_f32 = runtime.astype(&seq_out, MlxDtype::Float32).unwrap();
            runtime
                .evaluate_arrays(&[&nax_out_f32, &seq_out_f32, &nax_state, &seq_state])
                .unwrap();
            assert!(
                arrays_agree_within(&nax_out_f32, &seq_out_f32, 2e-2).unwrap(),
                "chunkwise NAX GDN outputs diverged at {activation_dtype:?} Hv={value_head_count} B={batch_size} T={token_count}"
            );
            assert!(
                arrays_agree_within(&nax_state, &seq_state, 2e-2).unwrap(),
                "chunkwise NAX GDN final state diverged at {activation_dtype:?} Hv={value_head_count} B={batch_size} T={token_count}"
            );
        }
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_return_none_from_chunkwise_nax_gdn_when_disabled_or_outside_contract() {
    let runtime = test_runtime();
    let mut chunkwise = GatedDeltaChunkwiseNaxKernels::declare().expect("chunkwise declares");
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
    let state = runtime
        .zeros(&[1, 32, 128, 128], MlxDtype::Float32)
        .unwrap();
    let short_inputs = GatedDeltaInputs {
        queries: &queries,
        keys: &queries,
        values: &values,
        decays: &rates,
        update_rates: &rates,
        recurrent_state: &state,
    };
    // Disabled kernel returns None even before geometry checks.
    assert!(
        chunkwise
            .run_if_supported(&runtime, None, &short_inputs)
            .expect("disabled returns Ok(None)")
            .is_none()
    );
    chunkwise.set_enabled(true);
    // Below minimum token length (`T = 63 < 64`) declines cleanly.
    assert!(
        chunkwise
            .run_if_supported(&runtime, None, &short_inputs)
            .expect("T < 64 returns Ok(None)")
            .is_none()
    );
    // Unsupported `Hv = 16` declines cleanly.
    let small_hv_values = runtime
        .zeros(&[1, 64, 16, 128], MlxDtype::BFloat16)
        .unwrap();
    let small_hv_rates = runtime.zeros(&[1, 64, 16], MlxDtype::Float32).unwrap();
    let small_hv_state = runtime
        .zeros(&[1, 16, 128, 128], MlxDtype::Float32)
        .unwrap();
    let valid_q = runtime
        .zeros(&[1, 64, 16, 128], MlxDtype::BFloat16)
        .unwrap();
    assert!(
        chunkwise
            .run_if_supported(
                &runtime,
                None,
                &GatedDeltaInputs {
                    queries: &valid_q,
                    keys: &valid_q,
                    values: &small_hv_values,
                    decays: &small_hv_rates,
                    update_rates: &small_hv_rates,
                    recurrent_state: &small_hv_state,
                },
            )
            .expect("unsupported Hv returns Ok(None)")
            .is_none()
    );
    // Unsupported Float32 activation dtype declines cleanly.
    let fp32_queries = runtime.zeros(&[1, 64, 16, 128], MlxDtype::Float32).unwrap();
    let fp32_values = runtime.zeros(&[1, 64, 32, 128], MlxDtype::Float32).unwrap();
    let aligned_rates = runtime.zeros(&[1, 64, 32], MlxDtype::Float32).unwrap();
    assert!(
        chunkwise
            .run_if_supported(
                &runtime,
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
            .expect("unsupported Float32 returns Ok(None)")
            .is_none()
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_continuous_chunkwise_nax_bit_for_bit_at_aligned_boundary_checkpoints() {
    let runtime = test_runtime();
    let mut chunkwise = GatedDeltaChunkwiseNaxKernels::declare().expect("chunkwise declares");
    let sequential = qwen3_5_gated_delta_kernel().expect("sequential declares");
    if !gpu_supports_chunkwise_gdn_nax(&runtime, &chunkwise, &sequential, 48) {
        return;
    }
    chunkwise.set_enabled(true);

    for (activation_dtype, value_head_count, token_count, boundaries, interval) in [
        (MlxDtype::BFloat16, 32_i32, 256_i32, vec![64, 128, 192], 64),
        (MlxDtype::Float16, 48_i32, 270_i32, vec![128, 256], 128),
    ] {
        let queries = deterministic_typed(
            &runtime,
            &[1, token_count, 16, 128],
            0.6,
            0.25,
            activation_dtype,
        )
        .unwrap();
        let keys = deterministic_l2_normalized_typed(
            &runtime,
            &[1, token_count, 16, 128],
            1.4,
            activation_dtype,
        )
        .unwrap();
        let values = deterministic_typed(
            &runtime,
            &[1, token_count, value_head_count, 128],
            2.3,
            0.3,
            activation_dtype,
        )
        .unwrap();
        let decays =
            deterministic_unit_f32(&runtime, &[1, token_count, value_head_count], 0.9, true)
                .unwrap();
        let update_rates =
            deterministic_unit_f32(&runtime, &[1, token_count, value_head_count], 1.8, false)
                .unwrap();
        let state =
            deterministic_f32(&runtime, &[1, value_head_count, 128, 128], 3.0, 0.15).unwrap();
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
                &runtime,
                Some(&sequential),
                &inputs,
                &boundaries,
                interval,
            )
            .expect("checkpointed chunkwise runs")
            .expect("aligned boundaries use chunkwise NAX");
        let (continuous_out, continuous_state) = chunkwise
            .run_if_supported(&runtime, Some(&sequential), &inputs)
            .expect("continuous chunkwise runs")
            .expect("continuous uses chunkwise NAX");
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
            continuous_out_f32.to_vec_f32().unwrap(),
            "checkpointed chunkwise NAX outputs must be bit-identical to continuous chunkwise NAX"
        );
        assert_eq!(
            checkpointed.next_recurrent_state.to_vec_f32().unwrap(),
            continuous_state.to_vec_f32().unwrap(),
            "checkpointed chunkwise NAX final state must be bit-identical to continuous chunkwise NAX"
        );
        assert_eq!(
            checkpointed.recurrent_boundary_states.len(),
            boundaries.len()
        );
        // Negative/boundary: unaligned checkpoint position declines cleanly (`Ok(None)`),
        // and empty checkpoint slice returns an error.
        assert!(
            chunkwise
                .run_with_boundary_checkpoints_if_supported(
                    &runtime,
                    Some(&sequential),
                    &inputs,
                    &[100],
                    100,
                )
                .expect("unaligned declines cleanly")
                .is_none()
        );
        assert!(
            chunkwise
                .run_with_boundary_checkpoints_if_supported(
                    &runtime,
                    Some(&sequential),
                    &inputs,
                    &[],
                    interval,
                )
                .is_err()
        );
    }
}

fn assert_chunkwise_tier_matches_sequential_across_prefill_shapes(
    runtime: &MlxRuntime,
    chunkwise: &GatedDeltaChunkwiseNaxKernels,
    sequential: &mlx_bridge::MlxMetalKernel,
) {
    for (activation_dtype, value_head_count) in
        [(MlxDtype::BFloat16, 32_i32), (MlxDtype::Float16, 48_i32)]
    {
        for (batch_size, token_count) in [(1_i32, 64_i32), (1, 65), (1, 99), (2, 128), (1, 2_048)] {
            let queries = deterministic_typed(
                runtime,
                &[batch_size, token_count, 16, 128],
                0.45,
                0.25,
                activation_dtype,
            )
            .unwrap();
            let keys = deterministic_l2_normalized_typed(
                runtime,
                &[batch_size, token_count, 16, 128],
                1.35,
                activation_dtype,
            )
            .unwrap();
            let values = deterministic_typed(
                runtime,
                &[batch_size, token_count, value_head_count, 128],
                2.25,
                0.3,
                activation_dtype,
            )
            .unwrap();
            let decays = deterministic_unit_f32(
                runtime,
                &[batch_size, token_count, value_head_count],
                0.85,
                true,
            )
            .unwrap();
            let update_rates = deterministic_unit_f32(
                runtime,
                &[batch_size, token_count, value_head_count],
                1.75,
                false,
            )
            .unwrap();
            let state = deterministic_f32(
                runtime,
                &[batch_size, value_head_count, 128, 128],
                2.95,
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
                qwen3_5_gated_delta_sequence(runtime, Some(sequential), &inputs)
                    .expect("sequential runs");
            let tier_out_f32 = runtime.astype(&tier_out, MlxDtype::Float32).unwrap();
            let seq_out_f32 = runtime.astype(&seq_out, MlxDtype::Float32).unwrap();
            runtime
                .evaluate_arrays(&[&tier_out_f32, &seq_out_f32, &tier_state, &seq_state])
                .unwrap();
            assert!(
                arrays_agree_within(&tier_out_f32, &seq_out_f32, 2e-2).unwrap(),
                "Metal 3 simdgroup chunkwise outputs diverged at {activation_dtype:?} Hv={value_head_count} B={batch_size} T={token_count}"
            );
            assert!(
                arrays_agree_within(&tier_state, &seq_state, 2e-2).unwrap(),
                "Metal 3 simdgroup chunkwise final state diverged at {activation_dtype:?} Hv={value_head_count} B={batch_size} T={token_count}"
            );
        }
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_sequential_gated_delta_on_metal3_simdgroup_tier_and_boundary_checkpoints() {
    let runtime = test_runtime();
    let mut simdgroup_kernels =
        GatedDeltaChunkwiseNaxKernels::declare_simdgroup().expect("simdgroup tier declares");
    assert_eq!(
        simdgroup_kernels.tier(),
        GatedDeltaChunkwiseTier::Metal3Simdgroup
    );
    assert_eq!(
        simdgroup_kernels.tier().kernel_use_id(),
        "gated_delta_chunkwise_simdgroup"
    );
    let sequential = qwen3_5_gated_delta_kernel().expect("sequential declares");
    for value_head_count in [32_i32, 48_i32] {
        assert!(
            prove_gated_delta_chunkwise_nax_kernels(
                &runtime,
                &simdgroup_kernels,
                &sequential,
                value_head_count,
            )
            .expect("Metal 3 simdgroup proof runs"),
            "Metal 3 simdgroup chunkwise WY GDN (Hv={value_head_count}) must match sequential GDN"
        );
    }
    assert_chunkwise_tier_matches_sequential_across_prefill_shapes(
        &runtime,
        &simdgroup_kernels,
        &sequential,
    );

    simdgroup_kernels.set_enabled(true);
    let queries =
        deterministic_typed(&runtime, &[1, 270, 16, 128], 0.65, 0.25, MlxDtype::BFloat16).unwrap();
    let keys =
        deterministic_l2_normalized_typed(&runtime, &[1, 270, 16, 128], 1.45, MlxDtype::BFloat16)
            .unwrap();
    let values =
        deterministic_typed(&runtime, &[1, 270, 48, 128], 2.35, 0.3, MlxDtype::BFloat16).unwrap();
    let decays = deterministic_unit_f32(&runtime, &[1, 270, 48], 0.95, true).unwrap();
    let update_rates = deterministic_unit_f32(&runtime, &[1, 270, 48], 1.85, false).unwrap();
    let state = deterministic_f32(&runtime, &[1, 48, 128, 128], 3.05, 0.15).unwrap();
    let inputs = GatedDeltaInputs {
        queries: &queries,
        keys: &keys,
        values: &values,
        decays: &decays,
        update_rates: &update_rates,
        recurrent_state: &state,
    };
    let checkpointed = simdgroup_kernels
        .run_with_boundary_checkpoints_if_supported(
            &runtime,
            Some(&sequential),
            &inputs,
            &[64, 128, 192, 256],
            64,
        )
        .expect("simdgroup checkpointed runs")
        .expect("aligned boundaries use simdgroup chunkwise");
    let (continuous_out, continuous_state) = simdgroup_kernels
        .run_if_supported(&runtime, Some(&sequential), &inputs)
        .expect("simdgroup continuous runs")
        .expect("continuous uses simdgroup chunkwise");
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
        continuous_out_f32.to_vec_f32().unwrap(),
        "checkpointed Metal 3 simdgroup outputs must match continuous bit-for-bit"
    );
    assert_eq!(
        checkpointed.next_recurrent_state.to_vec_f32().unwrap(),
        continuous_state.to_vec_f32().unwrap(),
        "checkpointed Metal 3 simdgroup final state must match continuous bit-for-bit"
    );
}
