//! Hardware journey entry points for the prompt-prefill ANE vs MLX GPU parity
//! benchmark and Phase 0 real-checkpoint Qwen4-35B-A3B audits (#3626).

use serial_test::serial;

use super::attention_parity;
use super::elementwise_and_conv_parity;
use super::gated_delta_parity;
use super::gemm_and_mlp_parity;
use super::parity_harness::{ProgressReporter, print_parity_scorecard};
use super::qwen4_parity;
use super::qwen4_phase0_audit;
use super::qwen4_phase2_mixer_out;
use super::qwen4_phase3_dual_engine;
use super::w8a8_mlp_parity;
use crate::support::mlx_projection::initialize_runtime;

#[test]
#[serial(neural_engine)]
#[ignore = "measures ANE vs MLX GPU performance parity across five prompt-prefill math families on real hardware"]
fn should_measure_prefill_math_parity_across_operations() {
    let runtime = initialize_runtime();
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    let mut progress = ProgressReporter::start(5);
    let mut scorecard_rows = Vec::new();

    eprintln!("[prefill-parity] Family 1/5: Causal Scaled Dot-Product Attention (weightless)");
    scorecard_rows.extend(attention_parity::measure_attention_family(
        &runtime,
        scratch_directory.path(),
    ));
    progress.mark_stage_done("Causal SDPA");

    eprintln!("[prefill-parity] Family 2/5: Gated DeltaNet Chunked Recurrence (weightless)");
    scorecard_rows.extend(gated_delta_parity::measure_gated_delta_family(
        &runtime,
        scratch_directory.path(),
    ));
    progress.mark_stage_done("Gated DeltaNet");

    eprintln!("[prefill-parity] Family 3/5: Static & Dynamic Weightless GEMM");
    scorecard_rows.extend(gemm_and_mlp_parity::measure_gemm_family(
        &runtime,
        scratch_directory.path(),
    ));
    progress.mark_stage_done("Static & Dynamic GEMM");

    eprintln!("[prefill-parity] Family 4/5: Whole SwiGLU MLP Block");
    scorecard_rows.extend(gemm_and_mlp_parity::measure_mlp_family(
        &runtime,
        scratch_directory.path(),
    ));
    progress.mark_stage_done("Whole SwiGLU MLP");

    eprintln!("[prefill-parity] Family 5/5: Non-Matmul Ops (Conv1d+SiLU, SwiGLU, Hadamard)");
    scorecard_rows.extend(elementwise_and_conv_parity::measure_non_matmul_family(
        &runtime,
        scratch_directory.path(),
    ));
    progress.mark_stage_done("Non-Matmul Ops");

    print_parity_scorecard(&scorecard_rows);
}

#[test]
#[serial(neural_engine)]
#[ignore = "deep-dive benchmark of CoreML8 native INT8 W8A8 (static & dynamic per-token) linear projections and SwiGLU MLPs on ANE vs Apple Silicon MLX GPU"]
fn should_measure_w8a8_dynamic_mlp_and_projection_parity() {
    let runtime = initialize_runtime();
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    let scorecard_rows = w8a8_mlp_parity::measure_w8a8_sweep(&runtime, scratch_directory.path());
    print_parity_scorecard(&scorecard_rows);
}

#[test]
#[serial(neural_engine)]
#[ignore = "measures every dense 8-bit projection and shared-expert block of Qwen4-35B-A3B on MLX GPU (8-bit affine) vs ANE W8A8"]
fn should_measure_qwen4_dense_prefill_ane_parity() {
    let runtime = initialize_runtime();
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    let scorecard_rows =
        qwen4_parity::measure_qwen4_dense_candidates(&runtime, scratch_directory.path());
    print_parity_scorecard(&scorecard_rows);
}

#[test]
#[serial(neural_engine)]
#[ignore = "Phase 0 (#3626): audits real Qwen4-35B-A3B 40-layer activations, real-weight CoreML8 W8A8 parity (N1/N2/N3/N4), and full 40-layer chained ANE Shared Expert logit parity"]
fn should_audit_qwen4_real_checkpoint_activations_and_w8a8_parity() {
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    qwen4_phase0_audit::run_qwen4_phase0_audit(scratch_directory.path());
}

#[test]
#[serial(neural_engine)]
#[ignore = "Phase 0 ablation (#3626): isolates L00 StaW8 trigger and measures 40-layer chained fused DynW8 Shared Expert with FP16 out_gate"]
fn should_audit_qwen4_phase0_fused_dynw8_shared_expert() {
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    qwen4_phase0_audit::run_qwen4_phase0_shared_expert_ablation(scratch_directory.path(), false);
}

#[test]
#[serial(neural_engine)]
#[ignore = "Phase 0 control (#3626): 40-layer chained FP16-Control ANE Shared Expert to measure the FP16 MoE routing-tie floor"]
fn should_audit_qwen4_phase0_fp16_control_shared_expert() {
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    qwen4_phase0_audit::run_qwen4_phase0_shared_expert_ablation(scratch_directory.path(), true);
}

#[test]
#[serial(neural_engine)]
#[ignore = "Phase 2 (#3661): 40-layer multifunction ANE Mixer OUT parity (DynW8 vs FP16-Control) and 4096-token A-B-A tile-width benchmark (T=512 vs T=1024)"]
fn should_prove_qwen4_phase2_mixer_out_ane_parity_and_tile_width() {
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    qwen4_phase2_mixer_out::run_qwen4_phase2_mixer_out_proof(scratch_directory.path());
}

#[test]
#[serial(neural_engine)]
#[ignore = "Phase 3 (#3662): Qwen4 Dual-Engine Prefill real-hardware proof (Shared Expert FP16 + in_proj_z concurrent overlap and Attention-IN + Mixer OUT deep thermal offload)"]
fn should_prove_qwen4_phase3_dual_engine_prefill_overlap_and_thermal_offload() {
    let scratch_directory = tempfile::tempdir().expect("create scratch directory");
    qwen4_phase3_dual_engine::run_qwen4_phase3_dual_engine_proof(scratch_directory.path());
}
