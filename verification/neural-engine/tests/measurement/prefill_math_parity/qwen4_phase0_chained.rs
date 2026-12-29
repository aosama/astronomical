//! Shared Expert ANE MIL graph builders, L00 StaW8 root-cause ablation, and
//! full 40-layer chained real-ANE Shared Expert forward verification for
//! Phase 0 of Qwen4 Dual ANE + GPU Prompt Prefill (#3626).

use std::path::Path;
use std::time::{Duration, Instant};

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::documents::decoder_layer::accurate_activations::{
    accurate_sigmoid, accurate_silu,
};
use neural_engine::documents::mil_graph::MilGraph;
use neural_engine::documents::mil_graph_operations::{BinaryOperation, UnaryOperation};
use neural_engine::graph_interface::GraphFeature;
use neural_engine::mlx_hand_off::{channel_major_fp16, write_graph_input_fp16};
use qwen35::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderFeedForwardWeights;
use qwen35::qwen3_5_text::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use qwen35::qwen4_exp::layer_weights::flash_next_layer_weights;
use qwen35::{Qwen3_5TextModel, Qwen4ExpModelBaseExt as _, RequestDecoderStateStack};
use runtime_integration::MlxRuntime;

use super::parity_harness::{read_mlx_reference_f32, read_surface_channel_major};
use super::qwen4_phase0_model::{
    LayerProgressTracker, Qwen4LayerSnapshot, RealQwen4GpuCapture,
    compute_final_mixed_and_tail_logits, dequantize_affine_f32, embed_initial_lanes,
    gpu_shared_expert_breakdown, prepare_fresh_qwen4_state, run_gpu_moe_with_shared_breakdown,
    run_qwen4_layer_attention_prefix,
};
use super::qwen4_phase0_stats::{
    ChainedVerdictSummary, compare_host_against_mlx, report_greedy_near_tie_contract,
};
use super::w8a8_graph_helpers::{
    LinearStageMode, apply_block_hadamard_mlx, emit_linear_conv_stage, rotate_weight_rows_hadamard,
};
use crate::support::graph_program_loading::loaded_on_the_neural_engine;

pub(super) const AUDIT_TOKEN_COUNT: usize = 512;
pub(super) const COMPILE_BUDGET: Duration = Duration::from_secs(60);

/// Parameterization for building a Qwen4 Shared Expert MIL graph.
#[derive(Clone, Copy)]
pub(super) struct SharedExpertGraphConfig {
    pub(super) label: &'static str,
    pub(super) program_tag: &'static str,
    pub(super) use_fp16: bool,
    pub(super) is_dynamic: bool,
    pub(super) fused_gate_up: bool,
    pub(super) fp16_out_gate: bool,
    pub(super) use_accurate_activations: bool,
    pub(super) use_hadamard_128: bool,
}

impl SharedExpertGraphConfig {
    fn stage_mode(&self, static_max: f32) -> LinearStageMode {
        if self.use_fp16 {
            LinearStageMode::Fp16Dense
        } else {
            LinearStageMode::w8a8(self.is_dynamic, static_max)
        }
    }

    fn out_gate_stage_mode(&self, static_max: f32) -> LinearStageMode {
        if self.use_fp16 || self.fp16_out_gate {
            LinearStageMode::Fp16Dense
        } else {
            LinearStageMode::w8a8(self.is_dynamic, static_max)
        }
    }
}

pub(super) struct SharedExpertRawWeights {
    pub(super) gate_w: Vec<f32>,
    pub(super) up_w: Vec<f32>,
    pub(super) down_w: Vec<f32>,
    pub(super) out_gate_w: Vec<f32>,
    pub(super) hidden: usize,
    pub(super) inter: usize,
}

pub(super) fn extract_shared_expert_weights(
    runtime: &MlxRuntime,
    moe_weights: &Qwen3_5MoEFeedForwardWeights,
) -> SharedExpertRawWeights {
    let (gate_w, inter, hidden) =
        dequantize_affine_f32(runtime, &moe_weights.shared_expert_gate_projection);
    let (up_w, _, _) = dequantize_affine_f32(runtime, &moe_weights.shared_expert_up_projection);
    let (down_w, _, _) = dequantize_affine_f32(runtime, &moe_weights.shared_expert_down_projection);
    let (out_gate_w, _, _) =
        dequantize_affine_f32(runtime, &moe_weights.shared_expert_output_gate_projection);
    SharedExpertRawWeights {
        gate_w,
        up_w,
        down_w,
        out_gate_w,
        hidden,
        inter,
    }
}

/// Evaluates one real Qwen4 Shared Expert layer on ANE, returning
/// `(ane_output_bf16, median_ane_ms, off_ane_ops)`.
pub(super) fn eval_real_shared_expert_ane(
    runtime: &MlxRuntime,
    ffn_input_bf16: &MlxArray,
    raw: &SharedExpertRawWeights,
    config: SharedExpertGraphConfig,
    static_max: f32,
    layer_index: usize,
    directory: &Path,
) -> (MlxArray, f64, usize) {
    let (input_for_ane, prepared_weights) = if config.use_hadamard_128 {
        let rotated_in = apply_block_hadamard_mlx(runtime, ffn_input_bf16, raw.hidden);
        let rotated = SharedExpertRawWeights {
            gate_w: rotate_weight_rows_hadamard(&raw.gate_w, raw.inter, raw.hidden),
            up_w: rotate_weight_rows_hadamard(&raw.up_w, raw.inter, raw.hidden),
            down_w: raw.down_w.clone(),
            out_gate_w: rotate_weight_rows_hadamard(&raw.out_gate_w, 1, raw.hidden),
            hidden: raw.hidden,
            inter: raw.inter,
        };
        (rotated_in, rotated)
    } else {
        (
            ffn_input_bf16.retain().expect("retain ffn input"),
            SharedExpertRawWeights {
                gate_w: raw.gate_w.clone(),
                up_w: raw.up_w.clone(),
                down_w: raw.down_w.clone(),
                out_gate_w: raw.out_gate_w.clone(),
                hidden: raw.hidden,
                inter: raw.inter,
            },
        )
    };
    let graph = build_shared_expert_graph(&prepared_weights, config, static_max);
    let program_name = format!("p0_se_l{layer_index}_{}", config.program_tag);
    let mut program = loaded_on_the_neural_engine(
        graph,
        directory,
        &program_name,
        "qwen4-phase0-se",
        COMPILE_BUDGET,
    )
    .expect("load ANE Shared Expert");
    let off_ane = program
        .placement_report()
        .expect("placement")
        .operations_off_neural_engine()
        .len();
    let (ane_out, ane_ms) = run_single_ane_eval(runtime, &mut program, &input_for_ane, raw.hidden);
    (ane_out, ane_ms, off_ane)
}

pub(super) fn build_shared_expert_graph(
    raw: &SharedExpertRawWeights,
    config: SharedExpertGraphConfig,
    static_max: f32,
) -> MilGraph {
    let mut graph = MilGraph::new();
    let x = graph.input(GraphFeature::new("x", raw.hidden, AUDIT_TOKEN_COUNT).expect("x"));
    let main_mode = config.stage_mode(static_max);
    let (gate, up) = if config.fused_gate_up {
        let mut gate_up_w = Vec::with_capacity(raw.gate_w.len() + raw.up_w.len());
        gate_up_w.extend_from_slice(&raw.gate_w);
        gate_up_w.extend_from_slice(&raw.up_w);
        let gate_up = emit_linear_conv_stage(
            &mut graph,
            &x,
            &gate_up_w,
            raw.inter * 2,
            raw.hidden,
            main_mode,
        );
        let gate_slice = graph.slice_axis(&gate_up, 1, 0, raw.inter).expect("gate");
        let up_slice = graph
            .slice_axis(&gate_up, 1, raw.inter, raw.inter)
            .expect("up");
        (gate_slice, up_slice)
    } else {
        let gate_proj = emit_linear_conv_stage(
            &mut graph,
            &x,
            &raw.gate_w,
            raw.inter,
            raw.hidden,
            main_mode,
        );
        let up_proj =
            emit_linear_conv_stage(&mut graph, &x, &raw.up_w, raw.inter, raw.hidden, main_mode);
        (gate_proj, up_proj)
    };
    let silu_gate = if config.use_accurate_activations {
        accurate_silu(&mut graph, &gate).expect("accurate silu")
    } else {
        graph
            .unary(UnaryOperation::Silu, &gate)
            .expect("builtin silu")
    };
    let swiglu = graph
        .binary(BinaryOperation::Multiply, &silu_gate, &up)
        .expect("swiglu mul");
    let down = emit_linear_conv_stage(
        &mut graph,
        &swiglu,
        &raw.down_w,
        raw.hidden,
        raw.inter,
        config.stage_mode(static_max * 2.0),
    );
    let gate_logit = emit_linear_conv_stage(
        &mut graph,
        &x,
        &raw.out_gate_w,
        1,
        raw.hidden,
        config.out_gate_stage_mode(static_max),
    );
    let gate_scale = if config.use_accurate_activations {
        accurate_sigmoid(&mut graph, &gate_logit).expect("accurate sigmoid")
    } else {
        graph
            .unary(UnaryOperation::Sigmoid, &gate_logit)
            .expect("builtin sigmoid")
    };
    let gated_out = graph
        .binary(BinaryOperation::Multiply, &down, &gate_scale)
        .expect("apply shared gate");
    graph.output("y", &gated_out).expect("y");
    graph
}

/// Loads a layer's Shared Expert raw weights and its GPU reference output on
/// `snapshot.ffn_block_input`, returning `None` if the layer is not MoE.
pub(super) fn load_shared_expert_layer_reference(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    snapshot: &Qwen4LayerSnapshot,
) -> Option<(SharedExpertRawWeights, Vec<f32>)> {
    let runtime = model.runtime();
    let weights_guard = model
        .forward_layer_weights(snapshot.layer_index)
        .expect("layer weights");
    let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(moe_weights) =
        &weights_guard.decoder_layer_weights().mlp_weights
    else {
        return None;
    };
    let (_, gpu_gated_shared) = gpu_shared_expert_breakdown(
        model,
        compiled_swiglu,
        &snapshot.ffn_block_input,
        moe_weights,
    );
    let gpu_ref = read_mlx_reference_f32(runtime, &gpu_gated_shared);
    let raw = extract_shared_expert_weights(runtime, moe_weights);
    Some((raw, gpu_ref))
}

/// 4-way root-cause ablation on Layer 0 isolating the CoreML8 compiler bug
/// where static `W8A8` `conv_int8` feeding built-in `UnaryOperation::Silu`
/// produces uncorrelated output until replaced with `accurate_silu`.
pub(super) fn diagnose_l0_static_w8a8_bug(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    l0_snap: &Qwen4LayerSnapshot,
    directory: &Path,
) {
    let runtime = model.runtime();
    let Some((raw, gpu_ref)) = load_shared_expert_layer_reference(model, compiled_swiglu, l0_snap)
    else {
        return;
    };
    let static_max = l0_snap.ffn_input_stats.p999_abs.max(1.0);
    eprintln!("\n=== L00 StaW8 ROOT-CAUSE ABLATION (p999={static_max:.3}) ===");
    for (tag, label, fused_gate_up, fp16_out_gate, use_accurate_activations) in [
        (
            "a",
            "A: unfused + int8_og(1ch) + builtin",
            false,
            false,
            false,
        ),
        (
            "b",
            "B: unfused + fp16_og(1ch) + builtin",
            false,
            true,
            false,
        ),
        (
            "c",
            "C: fusedGU + fp16_og(1ch) + builtin",
            true,
            true,
            false,
        ),
        ("d", "D: fusedGU + fp16_og(1ch) + accAct ", true, true, true),
    ] {
        let config = SharedExpertGraphConfig {
            label,
            program_tag: tag,
            use_fp16: false,
            is_dynamic: false,
            fused_gate_up,
            fp16_out_gate,
            use_accurate_activations,
            use_hadamard_128: false,
        };
        let (out, ms, off) = eval_real_shared_expert_ane(
            runtime,
            &l0_snap.ffn_block_input,
            &raw,
            config,
            static_max,
            0,
            directory,
        );
        let (cos, max_abs, non_fin) = compare_host_against_mlx(runtime, &gpu_ref, &out);
        eprintln!(
            "  {label} | {ms:.2} ms | cos={cos:.6} | max={max_abs:.2e} | nonfin={non_fin} | off={off}"
        );
    }
    eprintln!("============================================================\n");
}

/// Runs all 40 Qwen4 layers end-to-end, replacing every layer's Shared Expert
/// output with real ANE execution (`off_ane == 0`, `non_finite == 0`) using
/// `config`, then reports chained hidden cosine, raw-logit cosine, and greedy
/// argmax near-tie agreement over the last 32 prompt positions.
pub(super) fn run_chained_40_layer_shared_expert(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    token_ids: &[u32],
    gpu_capture: &RealQwen4GpuCapture,
    config: SharedExpertGraphConfig,
    log_layer_drift: bool,
    directory: &Path,
) {
    let layer_count = model.config.layer_count() as usize;
    let token_count = token_ids.len();
    eprintln!(
        "=== 40-LAYER CHAINED REAL-ANE SHARED EXPERT: {} (T={token_count}) ===",
        config.label
    );
    let mut decoder_state = prepare_fresh_qwen4_state(model, token_ids);
    let mut lanes = embed_initial_lanes(model, token_ids);
    let mut total_ane_ms = 0.0_f64;
    let mut total_build_s = 0.0_f64;
    let mut worst_layer_se = (0_usize, 1.0_f64);
    let mut progress = LayerProgressTracker::start(config.label, layer_count);

    for (layer_index, ref_snapshot) in gpu_capture
        .layer_snapshots
        .iter()
        .enumerate()
        .take(layer_count)
    {
        let layer_run = ChainedLayerContext {
            layer_index,
            layer_count,
            token_count,
            config,
            log_layer_drift,
            ref_snapshot,
            directory,
        };
        let (next_lanes, ane_ms, build_s, se_cos) = run_one_chained_shared_expert_layer(
            model,
            compiled_swiglu,
            &lanes,
            &mut decoder_state,
            &layer_run,
        );
        total_build_s += build_s;
        total_ane_ms += ane_ms;
        if se_cos < worst_layer_se.1 {
            worst_layer_se = (layer_index, se_cos);
        }
        lanes = next_lanes;
        progress.advance(layer_index + 1);
    }

    let (chained_hidden, chained_logits, _) = compute_final_mixed_and_tail_logits(
        model,
        &lanes,
        token_count,
        gpu_capture.tail_token_count,
    );
    let hidden_cmp = compare_values(&gpu_capture.final_mixed_hidden_f32, &chained_hidden)
        .expect("compare chained hidden");
    let logits_cmp = compare_values(&gpu_capture.tail_logits_f32, &chained_logits)
        .expect("compare chained logits");
    report_greedy_near_tie_contract(
        &gpu_capture.tail_logits_f32,
        &chained_logits,
        ChainedVerdictSummary {
            positions: gpu_capture.tail_token_count,
            vocab_size: gpu_capture.vocab_size,
            hidden_cosine: hidden_cmp.cosine_similarity,
            logit_cosine: logits_cmp.cosine_similarity,
            max_logit_diff: logits_cmp.maximum_absolute_error,
            worst_layer_se,
            total_ane_eval_ms: total_ane_ms,
            total_compile_load_s: total_build_s,
        },
    );
}

struct ChainedLayerContext<'a> {
    layer_index: usize,
    layer_count: usize,
    token_count: usize,
    config: SharedExpertGraphConfig,
    log_layer_drift: bool,
    ref_snapshot: &'a Qwen4LayerSnapshot,
    directory: &'a Path,
}

fn run_one_chained_shared_expert_layer(
    model: &Qwen3_5TextModel,
    compiled_swiglu: &MlxCompiledSwiGlu,
    lanes: &MlxArray,
    decoder_state: &mut RequestDecoderStateStack,
    ctx: &ChainedLayerContext<'_>,
) -> (MlxArray, f64, f64, f64) {
    let runtime = model.runtime();
    let weights_guard = model
        .forward_layer_weights(ctx.layer_index)
        .expect("layer weights");
    let layer_weights = weights_guard.decoder_layer_weights();
    let flash_next = flash_next_layer_weights(layer_weights).expect("Flash-Next layer");
    let (_, _, feed_forward_read) = run_qwen4_layer_attention_prefix(
        model,
        lanes,
        layer_weights,
        flash_next,
        decoder_state,
        ctx.layer_index,
        ctx.token_count as i32,
    );
    let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(moe_weights) =
        &layer_weights.mlp_weights
    else {
        panic!("expected MoE weights on layer {}", ctx.layer_index);
    };
    let (moe_output_gpu, _, gpu_gated_shared) = run_gpu_moe_with_shared_breakdown(
        model,
        compiled_swiglu,
        &feed_forward_read.block_input,
        moe_weights,
        ctx.layer_index,
    );
    runtime
        .evaluate_arrays(&[
            &feed_forward_read.block_input,
            &moe_output_gpu,
            &gpu_gated_shared,
        ])
        .expect("evaluate chained layer inputs");
    let raw_weights = extract_shared_expert_weights(runtime, moe_weights);
    let build_started = Instant::now();
    let (ane_gated_shared, ane_ms, off_ane) = eval_real_shared_expert_ane(
        runtime,
        &feed_forward_read.block_input,
        &raw_weights,
        ctx.config,
        2.0,
        ctx.layer_index,
        ctx.directory,
    );
    let build_s = build_started.elapsed().as_secs_f64();
    assert_eq!(
        off_ane, 0,
        "fail-closed: chained layer {} off_ane > 0",
        ctx.layer_index
    );
    let gpu_se_ref = read_mlx_reference_f32(runtime, &gpu_gated_shared);
    let (layer_se_cos, _, layer_non_fin) =
        compare_host_against_mlx(runtime, &gpu_se_ref, &ane_gated_shared);
    assert_eq!(
        layer_non_fin, 0,
        "non-finite ANE Shared Expert on L{}",
        ctx.layer_index
    );
    let moe_output_ane = replace_shared_expert_contribution(
        runtime,
        &moe_output_gpu,
        &gpu_gated_shared,
        &ane_gated_shared,
    );
    let next_lanes = model
        .flash_next()
        .write_back_to_lanes(&moe_output_ane, &feed_forward_read)
        .expect("write back chained ANE lanes");
    runtime
        .evaluate_arrays(&[&next_lanes])
        .expect("evaluate chained lanes");
    log_chained_layer_drift(
        runtime,
        ctx,
        &feed_forward_read.block_input,
        layer_se_cos,
        ane_ms,
    );
    (next_lanes, ane_ms, build_s, layer_se_cos)
}

fn log_chained_layer_drift(
    runtime: &MlxRuntime,
    ctx: &ChainedLayerContext<'_>,
    ffn_input: &MlxArray,
    layer_se_cos: f64,
    ane_ms: f64,
) {
    if ctx.log_layer_drift && (ctx.layer_index % 5 == 0 || ctx.layer_index + 1 == ctx.layer_count) {
        let ref_ffn = read_mlx_reference_f32(runtime, &ctx.ref_snapshot.ffn_block_input);
        let (in_cos, _, _) = compare_host_against_mlx(runtime, &ref_ffn, ffn_input);
        eprintln!(
            "  [chain] L{:02}: ffn_in_cos={in_cos:.6} | se_cos={layer_se_cos:.6} | ane={ane_ms:.2}ms",
            ctx.layer_index
        );
    }
}

fn replace_shared_expert_contribution(
    runtime: &MlxRuntime,
    moe_output_gpu: &MlxArray,
    gpu_gated_shared: &MlxArray,
    ane_gated_shared: &MlxArray,
) -> MlxArray {
    let ane_f32 = runtime
        .astype(ane_gated_shared, MlxDtype::Float32)
        .expect("ane f32");
    let gpu_se_f32 = runtime
        .astype(gpu_gated_shared, MlxDtype::Float32)
        .expect("gpu se f32");
    let moe_f32 = runtime
        .astype(moe_output_gpu, MlxDtype::Float32)
        .expect("moe f32");
    let delta_f32 = runtime.subtract(&ane_f32, &gpu_se_f32).expect("delta");
    let replaced_f32 = runtime.add(&moe_f32, &delta_f32).expect("replace se");
    runtime
        .astype(&replaced_f32, moe_output_gpu.dtype())
        .expect("cast back bf16")
}

/// Evaluates one loaded `[C_in, T] -> [C_out, T]` graph program on ANE with
/// warmup + 3-sample median, returning `[1, T, C_out]` bf16 output and median ms.
pub(super) fn run_single_ane_eval(
    runtime: &MlxRuntime,
    program: &mut CoreMlGraphProgram,
    token_major_in: &MlxArray,
    output_channels: usize,
) -> (MlxArray, f64) {
    let channel_major = channel_major_fp16(runtime, token_major_in).expect("channel major fp16");
    runtime
        .evaluate_arrays(&[&channel_major])
        .expect("eval channel major input");
    write_graph_input_fp16(&channel_major, program, "x").expect("write ANE input");
    let _ = program.predict().expect("ANE warmup predict");
    let mut times_ms = [0.0_f64; 3];
    for slot in &mut times_ms {
        *slot = program.predict().expect("ANE predict").as_secs_f64() * 1_000.0;
    }
    times_ms.sort_by(f64::total_cmp);
    let out_cm = read_surface_channel_major(runtime, program, "y", MlxDtype::BFloat16);
    let out_2d = runtime.transpose_axes(&out_cm, &[1, 0]).expect("tm 2d");
    let out_tm = runtime
        .reshape(
            &out_2d,
            &[1, AUDIT_TOKEN_COUNT as i32, output_channels as i32],
        )
        .expect("tm 3d");
    runtime.evaluate_arrays(&[&out_tm]).expect("eval ANE out");
    (out_tm, times_ms[1])
}
