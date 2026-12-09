//! Flash-Next's fused lane-mixing kernels against the composed steps they
//! replace: the mix gate, the write-back weights and the write-back must
//! give the same bits, for one reply token and for a drafted block's rows.
//!
//! Random bfloat16 operands at Flash-Next's widths (four lanes of 2,560)
//! and at a small width that leaves a threadgroup partly empty, spread
//! near zero and far past where a sigmoid saturates. No model on
//! disk. Run with `cargo test-fused-lane-mixing`. Seconds.

use model_serving::qwen4_exp::hyper_connection::fused_lane_mixing_matches_the_composed_steps;
use model_serving::qwen4_exp::lane_mixing_kernels::LaneMixingKernels;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::serial;

fn kernel_runtime() -> MlxRuntime {
    let two_gigabytes = 2 * 1024 * 1024 * 1024;
    let memory_limits = MlxMemoryLimits::new(two_gigabytes, two_gigabytes / 4);
    MlxRuntime::initialize(memory_limits.expect("the limits are valid")).expect("MLX starts")
}

#[test]
#[ignore = "runs custom Metal kernels on the local GPU"]
#[serial]
fn should_match_the_composed_lane_mixing_steps_bit_for_bit_at_flash_next_widths() {
    let matches = fused_lane_mixing_matches_the_composed_steps(&kernel_runtime(), 4, 2_560)
        .expect("the kernels run");
    assert!(
        matches,
        "a fused lane-mixing kernel differs from the composed steps"
    );
}

#[test]
#[ignore = "runs custom Metal kernels on the local GPU"]
#[serial]
fn should_match_the_composed_lane_mixing_steps_at_qwen4_moe_widths() {
    let matches = fused_lane_mixing_matches_the_composed_steps(&kernel_runtime(), 4, 2_048)
        .expect("the kernels run");
    assert!(
        matches,
        "a fused lane-mixing kernel differs from the composed steps at Qwen4 MoE widths"
    );
}

#[test]
#[ignore = "runs custom Metal kernels on the local GPU"]
#[serial]
fn should_match_the_composed_steps_when_a_row_is_shorter_than_a_threadgroup() {
    let matches = fused_lane_mixing_matches_the_composed_steps(&kernel_runtime(), 2, 5)
        .expect("the kernels run");
    assert!(matches, "a fused lane-mixing kernel differs on a short row");
}

#[test]
fn should_declare_no_kernels_for_a_lane_count_whose_inverse_is_not_exact() {
    for lane_count in [0, -4, 3, 6] {
        let kernels = LaneMixingKernels::declare(lane_count, 1e-6).expect("declaring cannot fail");
        assert!(
            kernels.is_none(),
            "{lane_count} lanes must keep the composed steps"
        );
    }
}

#[test]
#[ignore = "runs custom Metal kernels on the local GPU"]
#[serial]
fn should_refuse_invalid_inputs_for_prefill_write_back_and_grouped_rms_norm() {
    let runtime = kernel_runtime();
    let kernels = LaneMixingKernels::declare(4, 1e-6)
        .expect("declare")
        .expect("4 lanes supported");
    let lanes = runtime
        .zeros(&[1, 2, 16], mlx_bridge::MlxDtype::BFloat16)
        .expect("lanes");
    let block_output = runtime
        .zeros(&[1, 2, 4], mlx_bridge::MlxDtype::BFloat16)
        .expect("block");
    let lane_weights = runtime
        .zeros(&[1, 2, 4], mlx_bridge::MlxDtype::BFloat16)
        .expect("weights");
    let scale = runtime
        .zeros(&[16], mlx_bridge::MlxDtype::Float32)
        .expect("scale");
    let bad_scale_dtype = runtime
        .zeros(&[16], mlx_bridge::MlxDtype::BFloat16)
        .expect("bf16 scale");
    let bad_block_width = runtime
        .zeros(&[1, 2, 5], mlx_bridge::MlxDtype::BFloat16)
        .expect("mismatched block");

    assert!(
        kernels
            .write_back_and_grouped_rms_norm(
                &runtime,
                &lanes,
                &block_output,
                &lane_weights,
                &bad_scale_dtype,
                1e-6,
            )
            .expect("wrong scale dtype returns Ok(None)")
            .is_none()
    );
    assert!(
        kernels
            .write_back_and_grouped_rms_norm(
                &runtime,
                &lanes,
                &bad_block_width,
                &lane_weights,
                &scale,
                1e-6,
            )
            .expect("mismatched width returns Ok(None)")
            .is_none()
    );
    assert!(
        kernels
            .write_back_and_grouped_rms_norm(
                &runtime,
                &lanes,
                &block_output,
                &lane_weights,
                &scale,
                1e-5,
            )
            .expect("mismatched epsilon returns Ok(None)")
            .is_none()
    );
}
