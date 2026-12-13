use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    CHUNKWISE_GDN_NAX_MIN_TOKENS, GatedDeltaChunkwiseNaxKernels, arrays_agree_within,
    deterministic_bf16, deterministic_f32, deterministic_l2_normalized_bf16,
    deterministic_unit_f32, prove_gated_delta_chunkwise_nax_kernels,
};
use crate::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::qwen3_5_core::model_math::gated_delta_sequence::{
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
    // multi-batch (`B = 2, T = 128`), and full serving prefill (`T = 2,048`) with zero decays.
    for (batch_size, token_count) in [(1_i32, 64_i32), (1, 65), (1, 99), (2, 128), (1, 2_048)] {
        let queries =
            deterministic_bf16(&runtime, &[batch_size, token_count, 16, 128], 0.4, 0.25).unwrap();
        let keys =
            deterministic_l2_normalized_bf16(&runtime, &[batch_size, token_count, 16, 128], 1.3)
                .unwrap();
        let values =
            deterministic_bf16(&runtime, &[batch_size, token_count, 32, 128], 2.2, 0.3).unwrap();
        let decays =
            deterministic_unit_f32(&runtime, &[batch_size, token_count, 32], 0.8, true).unwrap();
        let update_rates =
            deterministic_unit_f32(&runtime, &[batch_size, token_count, 32], 1.7, false).unwrap();
        let state = deterministic_f32(&runtime, &[batch_size, 32, 128, 128], 2.9, 0.15).unwrap();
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
            "chunkwise NAX GDN outputs diverged at B={batch_size} T={token_count}"
        );
        assert!(
            arrays_agree_within(&nax_state, &seq_state, 2e-2).unwrap(),
            "chunkwise NAX GDN final state diverged at B={batch_size} T={token_count}"
        );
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
    // Unsupported Float16 activation dtype declines cleanly.
    let fp16_queries = runtime.zeros(&[1, 64, 16, 128], MlxDtype::Float16).unwrap();
    let fp16_values = runtime.zeros(&[1, 64, 32, 128], MlxDtype::Float16).unwrap();
    let aligned_rates = runtime.zeros(&[1, 64, 32], MlxDtype::Float32).unwrap();
    assert!(
        chunkwise
            .run_if_supported(
                &runtime,
                None,
                &GatedDeltaInputs {
                    queries: &fp16_queries,
                    keys: &fp16_queries,
                    values: &fp16_values,
                    decays: &aligned_rates,
                    update_rates: &aligned_rates,
                    recurrent_state: &state,
                },
            )
            .expect("unsupported Float16 returns Ok(None)")
            .is_none()
    );
}
