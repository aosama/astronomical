//! Phase 0 real-checkpoint Qwen4-35B-A3B audit (#3626):
//! - Part A: 40-layer real activation audit on `synthetic_coding_fixture.txt`
//!   (peaks vs ANE's ~32,752 fp16 matmul cliff, outlier ratios, subnormal rate).
//! - Part B: Real-weight CoreML8 W8A8 single-layer parity comparing N1 (dynamic
//!   per-token), N2 (static calibrated), N3 (block-128 Hadamard), and N4
//!   (built-in `silu`/`sigmoid` vs `accurate_silu`/`accurate_sigmoid`) across
//!   Shared Expert, Mixer OUT, Linear-Attn IN, Full-Attn QKV, and `index_qk`.
//! - Part C: Full 40-layer chained Qwen4-35B-A3B forward replacing all 40
//!   Shared Experts with real CoreML8 ANE execution (`off_ane == 0`, fail-closed).

use std::path::Path;

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use qwen4_hybrid::Qwen3_5TextModel;
use qwen4_hybrid::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderLayerWeights,
};
use qwen4_hybrid::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use qwen4_hybrid::qwen4_exp::layer_weights::flash_next_layer_weights;
use runtime_integration::MlxRuntime;

use super::parity_harness::read_mlx_reference_f32;
use super::qwen4_phase0_chained::{
    AUDIT_TOKEN_COUNT, COMPILE_BUDGET, SharedExpertGraphConfig, diagnose_l0_static_w8a8_bug,
    eval_real_shared_expert_ane, load_shared_expert_layer_reference,
    run_chained_40_layer_shared_expert, run_single_ane_eval,
};
use super::qwen4_phase0_model::{
    Qwen4LayerSnapshot, RealQwen4GpuCapture, capture_real_qwen4_gpu_reference,
    dequantize_projection_f32, encode_coding_fixture_tokens, load_qwen4_audit_model,
};
use super::qwen4_phase0_stats::compare_host_against_mlx;
use super::w8a8_graph_helpers::{LinearStageMode, build_linear_projection_graph};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;

const TAIL_LOGIT_POSITIONS: usize = 32;
const ANE_MATMUL_OVERFLOW_CLIFF: f32 = 32_752.0;

const SHARED_EXPERT_VARIANTS: [SharedExpertGraphConfig; 4] = [
    SharedExpertGraphConfig {
        label: "StaW8+BuiltinAct",
        program_tag: "sta_builtin",
        use_fp16: false,
        is_dynamic: false,
        fused_gate_up: false,
        fp16_out_gate: false,
        use_accurate_activations: false,
        use_hadamard_128: false,
    },
    SharedExpertGraphConfig {
        label: "DynW8+BuiltinAct",
        program_tag: "dyn_builtin",
        use_fp16: false,
        is_dynamic: true,
        fused_gate_up: false,
        fp16_out_gate: false,
        use_accurate_activations: false,
        use_hadamard_128: false,
    },
    SharedExpertGraphConfig {
        label: "DynW8+AccAct(N1+N4)",
        program_tag: "dyn_acc",
        use_fp16: false,
        is_dynamic: true,
        fused_gate_up: false,
        fp16_out_gate: false,
        use_accurate_activations: true,
        use_hadamard_128: false,
    },
    SharedExpertGraphConfig {
        label: "DynW8+Had128+Acc(N3)",
        program_tag: "dyn_had128_acc",
        use_fp16: false,
        is_dynamic: true,
        fused_gate_up: false,
        fp16_out_gate: false,
        use_accurate_activations: true,
        use_hadamard_128: true,
    },
];

/// Entry point for the Phase 0 real-checkpoint Qwen4-35B-A3B audit journey.
pub(super) fn run_qwen4_phase0_audit(scratch_directory: &Path) {
    let loaded = load_qwen4_audit_model();
    let token_ids = encode_coding_fixture_tokens(&loaded.tokenizer, AUDIT_TOKEN_COUNT);
    let compiled_swiglu = MlxCompiledSwiGlu::new().expect("compile SwiGLU");
    eprintln!(
        "[qwen4-phase0] Loaded real Qwen4 ({} layers, hidden={}, shared_inter={}) | tokens={}",
        loaded.model.config.layer_count(),
        loaded.model.config.hidden_size(),
        loaded.model.config.shared_expert_intermediate_size(),
        token_ids.len(),
    );

    let capture = capture_real_qwen4_gpu_reference(
        &loaded.model,
        &compiled_swiglu,
        &token_ids,
        TAIL_LOGIT_POSITIONS,
    );
    let probe_layers = print_part_a_activation_audit(&capture);
    audit_part_b_real_layer_slices(
        &loaded.model,
        &compiled_swiglu,
        &capture,
        &probe_layers,
        scratch_directory,
    );
    run_chained_40_layer_shared_expert(
        &loaded.model,
        &compiled_swiglu,
        &token_ids,
        &capture,
        SHARED_EXPERT_VARIANTS[2],
        false,
        scratch_directory,
    );
}

/// Focused follow-up ablation: isolates the `StaW8 = 0.014` trigger on Layer 0,
/// and runs 40-layer chained Qwen4-35B-A3B Shared Expert with fused `gate+up` +
/// exact FP16 `out_gate` (both `DynW8` and `FP16-Control`) to separate W8A8
/// quantization drift from 256-expert MoE router near-tie sensitivity.
pub(super) fn run_qwen4_phase0_shared_expert_ablation(scratch_directory: &Path, use_fp16: bool) {
    let loaded = load_qwen4_audit_model();
    let token_ids = encode_coding_fixture_tokens(&loaded.tokenizer, AUDIT_TOKEN_COUNT);
    let compiled_swiglu = MlxCompiledSwiGlu::new().expect("compile SwiGLU");
    let capture = capture_real_qwen4_gpu_reference(
        &loaded.model,
        &compiled_swiglu,
        &token_ids,
        TAIL_LOGIT_POSITIONS,
    );
    if !use_fp16 {
        diagnose_l0_static_w8a8_bug(
            &loaded.model,
            &compiled_swiglu,
            &capture.layer_snapshots[0],
            scratch_directory,
        );
    }
    let config = SharedExpertGraphConfig {
        label: if use_fp16 {
            "FP16-Control (fusedGU + fp16OG + accAct)"
        } else {
            "DynW8-Fused (fusedGU + fp16OG + accAct)"
        },
        program_tag: if use_fp16 { "fp16" } else { "dynw8f" },
        use_fp16,
        is_dynamic: !use_fp16,
        fused_gate_up: true,
        fp16_out_gate: true,
        use_accurate_activations: true,
        use_hadamard_128: false,
    };
    run_chained_40_layer_shared_expert(
        &loaded.model,
        &compiled_swiglu,
        &token_ids,
        &capture,
        config,
        true,
        scratch_directory,
    );
}

fn print_part_a_activation_audit(capture: &RealQwen4GpuCapture) -> Vec<usize> {
    eprintln!(
        "\n=== PHASE 0 PART A: REAL QWEN4-35B-A3B 40-LAYER ACTIVATION AUDIT (T={AUDIT_TOKEN_COUNT}) ==="
    );
    eprintln!(
        "Layer | Type | Lanes max | AttnIn max (rms / medPk / outl / sprd) | AttnOut | FfnIn max (rms / medPk / outl / sprd) | SE_Int | SE_Out | Subn%"
    );
    eprintln!("{}", "-".repeat(144));
    let mut worst_lanes = (0_usize, 0.0_f32);
    let mut worst_attn_in = (0_usize, 0.0_f32);
    let mut worst_ffn_in = (0_usize, 0.0_f32);
    let mut worst_ffn_outlier = (0_usize, 0.0_f32);
    let mut worst_se_inter = (0_usize, 0.0_f32);
    for snap in &capture.layer_snapshots {
        assert_eq!(snap.lanes_stats.non_finite_count, 0, "GPU lanes non-finite");
        assert_eq!(
            snap.ffn_input_stats.non_finite_count, 0,
            "GPU ffn non-finite"
        );
        update_peak(&mut worst_lanes, snap.layer_index, snap.lanes_stats.max_abs);
        update_peak(
            &mut worst_attn_in,
            snap.layer_index,
            snap.attn_input_stats.max_abs,
        );
        update_peak(
            &mut worst_ffn_in,
            snap.layer_index,
            snap.ffn_input_stats.max_abs,
        );
        update_peak(
            &mut worst_ffn_outlier,
            snap.layer_index,
            snap.ffn_input_stats.outlier_ratio,
        );
        update_peak(
            &mut worst_se_inter,
            snap.layer_index,
            snap.shared_inter_stats.max_abs,
        );
        print_layer_activation_row(snap);
    }
    eprintln!("{}", "-".repeat(144));
    eprintln!(
        "PEAKS: lanes={:.2} (L{}, {:.1}% of 32752 cliff) | attn_in={:.2} (L{}) | ffn_in={:.2} (L{}) | worst_ffn_outlier={:.1}x (L{}) | se_inter={:.2} (L{})\n",
        worst_lanes.1,
        worst_lanes.0,
        100.0 * worst_lanes.1 / ANE_MATMUL_OVERFLOW_CLIFF,
        worst_attn_in.1,
        worst_attn_in.0,
        worst_ffn_in.1,
        worst_ffn_in.0,
        worst_ffn_outlier.1,
        worst_ffn_outlier.0,
        worst_se_inter.1,
        worst_se_inter.0,
    );
    let mut probe_layers = vec![0, 1, 3, 20, 39, worst_ffn_in.0, worst_ffn_outlier.0];
    probe_layers.sort_unstable();
    probe_layers.dedup();
    probe_layers
}

fn update_peak(peak: &mut (usize, f32), layer_index: usize, value: f32) {
    if value > peak.1 {
        *peak = (layer_index, value);
    }
}

fn print_layer_activation_row(snap: &Qwen4LayerSnapshot) {
    let attn_spread =
        snap.attn_input_stats.max_token_peak / snap.attn_input_stats.min_token_peak.max(1e-6);
    let ffn_spread =
        snap.ffn_input_stats.max_token_peak / snap.ffn_input_stats.min_token_peak.max(1e-6);
    eprintln!(
        "  L{:02} | {:4} | {:9.2} | {:6.2} ({:4.2} / {:5.2} / {:4.1}x / {:4.1}x) | {:7.2} | {:6.2} ({:4.2} / {:5.2} / {:4.1}x / {:4.1}x) | {:6.2} | {:6.2} | {:4.2}%",
        snap.layer_index,
        if snap.is_full_attention {
            "FULL"
        } else {
            "GDN "
        },
        snap.lanes_stats.max_abs,
        snap.attn_input_stats.max_abs,
        snap.attn_input_stats.rms,
        snap.attn_input_stats.median_token_peak,
        snap.attn_input_stats.outlier_ratio,
        attn_spread,
        snap.attn_output_stats.max_abs,
        snap.ffn_input_stats.max_abs,
        snap.ffn_input_stats.rms,
        snap.ffn_input_stats.median_token_peak,
        snap.ffn_input_stats.outlier_ratio,
        ffn_spread,
        snap.shared_inter_stats.max_abs,
        snap.shared_out_stats.max_abs,
        snap.ffn_input_stats.subnormal_fraction * 100.0,
    );
}

fn audit_part_b_real_layer_slices(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    capture: &RealQwen4GpuCapture,
    probe_layers: &[usize],
    directory: &Path,
) {
    eprintln!("=== PHASE 0 PART B: REAL-WEIGHT COREML8 W8A8 SINGLE-LAYER PARITY ===");
    eprintln!(
        "Layer | Slice & Variant                    |  ANE ms |   Cosine |  MaxAbs  | NonFin | Off"
    );
    eprintln!("{}", "-".repeat(94));
    for &layer_index in probe_layers {
        let snapshot = &capture.layer_snapshots[layer_index];
        audit_shared_expert_layer(model, compiled_swiglu, snapshot, directory);
        audit_attention_in_and_out_layer(model, snapshot, directory);
    }
    eprintln!("{}\n", "-".repeat(94));
}

fn audit_shared_expert_layer(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    snapshot: &Qwen4LayerSnapshot,
    directory: &Path,
) {
    let runtime = model.runtime();
    let Some((raw_weights, gpu_ref)) =
        load_shared_expert_layer_reference(model, compiled_swiglu, snapshot)
    else {
        return;
    };
    let calibrated_max = snapshot.ffn_input_stats.p999_abs.max(1.0);
    for variant in SHARED_EXPERT_VARIANTS {
        let (ane_out, ane_ms, off_ane) = eval_real_shared_expert_ane(
            runtime,
            &snapshot.ffn_block_input,
            &raw_weights,
            variant,
            calibrated_max,
            snapshot.layer_index,
            directory,
        );
        let (cosine, max_abs, non_finite) = compare_host_against_mlx(runtime, &gpu_ref, &ane_out);
        eprintln!(
            "  L{:02} | SE {:<31} | {:7.2} | {:8.6} | {:8.2e} | {:6} | {:3}",
            snapshot.layer_index, variant.label, ane_ms, cosine, max_abs, non_finite, off_ane,
        );
        assert_eq!(off_ane, 0, "fail-closed: ANE Shared Expert had off_ane > 0");
    }
}

fn audit_attention_in_and_out_layer(
    model: &Qwen3_5TextModel,
    snapshot: &Qwen4LayerSnapshot,
    directory: &Path,
) {
    let layer_index = snapshot.layer_index;
    let weights_guard = model
        .forward_layer_weights(layer_index)
        .expect("layer weights");
    let layer_weights = weights_guard.decoder_layer_weights();
    let calibrated_max = snapshot.attn_input_stats.p999_abs.max(1.0);

    match &layer_weights.attention_weights {
        Qwen3_5AttentionWeights::Linear(linear_weights) if matches!(layer_index, 0 | 1 | 20) => {
            audit_concatenated_projections(
                model,
                layer_index,
                "LinAttn-IN(12352)",
                &snapshot.attn_block_input,
                &[
                    &linear_weights.input_queries_keys_values_projection,
                    &linear_weights.output_gate_projection,
                    &linear_weights.update_rate_projection,
                    &linear_weights.decay_interval_projection,
                ],
                calibrated_max,
                directory,
            );
        }
        Qwen3_5AttentionWeights::Full(full_weights) => {
            audit_concatenated_projections(
                model,
                layer_index,
                "FullAttn-QKV(9216)",
                &snapshot.attn_block_input,
                &[
                    &full_weights.query_projection,
                    &full_weights.key_projection,
                    &full_weights.value_projection,
                ],
                calibrated_max,
                directory,
            );
            if let Some(indexer) = flash_next_layer_weights(layer_weights)
                .and_then(|fnw| fnw.sparse_attention_indexer.as_ref())
            {
                audit_concatenated_projections(
                    model,
                    layer_index,
                    "FullAttn-IdxQK(640)",
                    &snapshot.attn_block_input,
                    &[&indexer.query_key_projection],
                    calibrated_max,
                    directory,
                );
            }
        }
        _ => {}
    }

    if matches!(layer_index, 0 | 3 | 39) {
        audit_mixer_out_layer(model, layer_weights, layer_index, directory);
    }
}

fn audit_mixer_out_layer(
    model: &Qwen3_5TextModel,
    layer_weights: &Qwen3_5DecoderLayerWeights,
    layer_index: usize,
    directory: &Path,
) {
    let runtime = model.runtime();
    let out_proj = match &layer_weights.attention_weights {
        Qwen3_5AttentionWeights::Linear(linear) => &linear.output_projection,
        Qwen3_5AttentionWeights::Full(full) => &full.output_projection,
    };
    let (out_w, out_c, in_c) = dequantize_projection_f32(runtime, out_proj);
    // Probe real `out_proj` weights on real-scale unit-RMS bf16 activations
    // matching post-norm/gated mixer outputs.
    let random_key = runtime
        .random_key(7000 + layer_index as u64)
        .expect("random key");
    let mixer_in = runtime
        .random_normal(
            &[1, AUDIT_TOKEN_COUNT as i32, in_c as i32],
            MlxDtype::BFloat16,
            0.0,
            0.5,
            &random_key,
        )
        .expect("mixer input");
    let gpu_out = model
        .quantized_linear(&mixer_in, out_proj)
        .expect("gpu mixer out");
    let gpu_ref = read_mlx_reference_f32(runtime, &gpu_out);
    audit_projection_pair(
        runtime,
        ProjectionAuditInput {
            layer_index,
            slice_name: "Mixer-OUT(4096->2048)",
            input_bf16: &mixer_in,
            row_major_weights: &out_w,
            output_channels: out_c,
            input_channels: in_c,
            static_max: 2.0,
            gpu_ref: &gpu_ref,
            directory,
        },
    );
}

fn audit_concatenated_projections(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    slice_name: &str,
    input_bf16: &MlxArray,
    projections: &[&Qwen3_5DenseProjection],
    calibrated_max: f32,
    directory: &Path,
) {
    let runtime = model.runtime();
    let mut concat_weights = Vec::new();
    let mut out_channels = 0_usize;
    let mut in_channels = 0_usize;
    let mut gpu_parts = Vec::with_capacity(projections.len());
    for proj in projections {
        let (weights_f32, out_c, in_c) = dequantize_projection_f32(runtime, proj);
        concat_weights.extend_from_slice(&weights_f32);
        out_channels += out_c;
        in_channels = in_c;
        gpu_parts.push(model.quantized_linear(input_bf16, *proj).expect("gpu proj"));
    }
    let gpu_out = if gpu_parts.len() == 1 {
        gpu_parts.pop().expect("single part")
    } else {
        let refs: Vec<&MlxArray> = gpu_parts.iter().collect();
        runtime
            .concatenate_axis(&refs, 2)
            .expect("concat gpu outputs")
    };
    let gpu_ref = read_mlx_reference_f32(runtime, &gpu_out);
    audit_projection_pair(
        runtime,
        ProjectionAuditInput {
            layer_index,
            slice_name,
            input_bf16,
            row_major_weights: &concat_weights,
            output_channels: out_channels,
            input_channels: in_channels,
            static_max: calibrated_max,
            gpu_ref: &gpu_ref,
            directory,
        },
    );
}

struct ProjectionAuditInput<'a> {
    layer_index: usize,
    slice_name: &'a str,
    input_bf16: &'a MlxArray,
    row_major_weights: &'a [f32],
    output_channels: usize,
    input_channels: usize,
    static_max: f32,
    gpu_ref: &'a [f32],
    directory: &'a Path,
}

fn audit_projection_pair(runtime: &MlxRuntime, audit: ProjectionAuditInput<'_>) {
    for (variant_tag, is_dynamic) in [("StaW8", false), ("DynW8", true)] {
        let mode = LinearStageMode::w8a8(is_dynamic, audit.static_max);
        let graph = build_linear_projection_graph(
            audit.input_channels,
            audit.output_channels,
            AUDIT_TOKEN_COUNT,
            audit.row_major_weights,
            mode,
        );
        let program_name = format!(
            "p0_l{}_{}_{}",
            audit.layer_index,
            audit.slice_name.replace(['(', ')', '-', '>'], "_"),
            variant_tag
        );
        let mut program = loaded_on_the_neural_engine(
            graph,
            audit.directory,
            &program_name,
            "qwen4-phase0",
            COMPILE_BUDGET,
        )
        .expect("load ANE projection");
        let off_ane = program
            .placement_report()
            .expect("placement")
            .operations_off_neural_engine()
            .len();
        let (ane_out, ane_ms) = run_single_ane_eval(
            runtime,
            &mut program,
            audit.input_bf16,
            audit.output_channels,
        );
        let (cosine, max_abs, non_finite) =
            compare_host_against_mlx(runtime, audit.gpu_ref, &ane_out);
        eprintln!(
            "  L{:02} | {:<34} | {:7.2} | {:8.6} | {:8.2e} | {:6} | {:3}",
            audit.layer_index,
            format!("{} {variant_tag}", audit.slice_name),
            ane_ms,
            cosine,
            max_abs,
            non_finite,
            off_ane,
        );
        assert_eq!(
            off_ane, 0,
            "fail-closed: ANE projection {} had off_ane > 0",
            audit.slice_name
        );
    }
}
