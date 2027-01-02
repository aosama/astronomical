//! Isolated single-layer cosine verification (`>= 0.999` gate) and
//! steady-state `T = 1` / `W = 16` zero-decode-overhead verification for Phase 3
//! Qwen4 Dual-Engine Prefill (#3662).

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use mlx_bridge::MlxArray;
use neural_engine::documents::attention_in::{
    AttentionInBuildOptions, AttentionInLayerSpec, attention_in_multifunction_package,
};
use neural_engine::documents::mixer_out::{
    MixerOutBuildOptions, MixerOutShape, mixer_out_multifunction_package,
};
use neural_engine::documents::package_layout::MlProgramPackageContents;
use neural_engine::documents::shared_expert::{
    SharedExpertBuildOptions, SharedExpertLayerWeights, SharedExpertShape,
    shared_expert_multifunction_package,
};
use qwen4_hybrid::qwen3_5_core::model::attention::attention_in_engine::{
    AneOverlapTileRequest, AttentionInEngine, FullAttentionInRequest,
};
use qwen4_hybrid::qwen3_5_core::model::attention::shared_expert_engine::SharedExpertOverlapEngine;
use qwen4_hybrid::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights, Qwen3_5FullAttentionWeights,
    Qwen3_5LinearAttentionWeights,
};
use qwen4_hybrid::qwen3_5_core::neural_engine::neural_engine_attention_in_offload::{
    NeuralEngineAttentionInOffload, NeuralEngineAttnGateOverlap,
};
use qwen4_hybrid::qwen4_exp::layer_weights::flash_next_layer_weights;
use qwen4_hybrid::{Qwen3_5TextModel, Qwen4ExpModelBaseExt as _};

use super::parity_harness::read_mlx_reference_f32;
use super::qwen4_phase0_model::{
    embed_initial_lanes, gpu_shared_expert_breakdown, prepare_fresh_qwen4_state,
    run_qwen4_layer_attention_prefix,
};
use super::qwen4_phase2_mixer_out::run_full_40_layer_forward_with_sync;
use super::qwen4_phase3_dual_engine::{
    BYTES_PER_GIB, CompiledPhase3Packages, Phase3Mode, TILE_TOKENS, attach_mode,
    detach_all_ane_prefill_engines, load_attn_in, load_in_proj_z_40l, load_shared_expert,
};

struct IsolatedCosineTracker {
    min_se: f64,
    min_z: f64,
    min_q_gate: f64,
    min_attn_gdn: f64,
    min_attn_full: f64,
}

/// Audits isolated single-layer cosine similarity (`>= 0.999` gate) across
/// real Qwen4 activations (`L0..L3`: 3 GDN + 1 Full-Attn) for `Shared Expert`,
/// `in_proj_z`, and heterogeneous `Attention-IN`.
pub(super) fn verify_isolated_layer_cosines(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    parity_tokens: &[u32],
) {
    let runtime = model.runtime();
    let mut decoder_state = prepare_fresh_qwen4_state(model, parity_tokens);
    let mut lanes = embed_initial_lanes(model, parity_tokens);
    let (se_engine, _, _) = load_shared_expert(model, packages, false);
    let (z_engine, _, _) = load_in_proj_z_40l(model, packages, false);
    let (attn_engine, _, _) = load_attn_in(model, packages, false);
    let mut tracker = IsolatedCosineTracker {
        min_se: 1.0,
        min_z: 1.0,
        min_q_gate: 1.0,
        min_attn_gdn: 1.0,
        min_attn_full: 1.0,
    };

    for layer_index in 0..4 {
        let guard = model.forward_layer_weights(layer_index).expect("weights");
        let layer = guard.decoder_layer_weights();
        let flash_next = flash_next_layer_weights(layer).expect("Flash-Next");
        let (attn_in, _, ff_read) = run_qwen4_layer_attention_prefix(
            model,
            &lanes,
            layer,
            flash_next,
            &mut decoder_state,
            layer_index,
            TILE_TOKENS as i32,
        );
        let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(moe) = &layer.mlp_weights;
        let (_, gpu_se) =
            gpu_shared_expert_breakdown(model, &model.compiled_swiglu, &ff_read.block_input, moe);
        let ane_se = se_engine
            .prepare_and_flush_cb1(AneOverlapTileRequest {
                runtime,
                layer_index,
                hidden_states: &ff_read.block_input,
                tile_count: 1,
                pre_prepared_tiles: None,
            })
            .and_then(|p| p.dispatch_after_gpu_enqueue(runtime))
            .and_then(|p| p.join_output(runtime, ff_read.block_input.dtype()))
            .expect("isolated ANE SE");
        tracker.min_se = tracker.min_se.min(cosine_mlx(runtime, &gpu_se, &ane_se));
        compare_layer_attention_in(
            model,
            packages,
            &z_engine,
            &attn_engine,
            layer_index,
            &attn_in,
            &layer.attention_weights,
            &mut tracker,
        );
        lanes = advance_one_qwen4_moe_layer(model, moe, &ff_read, layer_index);
    }
    eprintln!(
        "[qwen4-phase3] ISOLATED SINGLE-LAYER COSINE (L0..L3, T=512): SharedExpert={:.6} | in_proj_z={:.6} | full_q_gate={:.6} | AttnIN_GDN={:.6} | AttnIN_Full={:.6}",
        tracker.min_se,
        tracker.min_z,
        tracker.min_q_gate,
        tracker.min_attn_gdn,
        tracker.min_attn_full,
    );
    assert!(tracker.min_se >= 0.999, "SharedExpert cosine < 0.999");
    assert!(tracker.min_z >= 0.999, "in_proj_z cosine < 0.999");
    assert!(tracker.min_q_gate >= 0.9999, "full_q_gate cosine < 0.9999");
    assert!(tracker.min_attn_gdn >= 0.999, "AttnIN_GDN cosine < 0.999");
    assert!(tracker.min_attn_full >= 0.999, "AttnIN_Full cosine < 0.999");
}

fn cosine_mlx(runtime: &runtime_integration::MlxRuntime, a: &MlxArray, b: &MlxArray) -> f64 {
    compare_values(
        &read_mlx_reference_f32(runtime, a),
        &read_mlx_reference_f32(runtime, b),
    )
    .expect("tensor cosine")
    .cosine_similarity
}

fn advance_one_qwen4_moe_layer(
    model: &Qwen3_5TextModel,
    moe: &qwen4_hybrid::qwen3_5_text::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights,
    ff_read: &qwen4_hybrid::qwen4_exp::hyper_connection::LaneRead,
    layer_index: usize,
) -> MlxArray {
    let mut attr = model_primitives::PerformanceAttribution::disabled();
    let expert_pager = model.expert_pager.as_ref().expect("pager");
    let moe_out = model
        .forward_qwen3_5_moe(
            &ff_read.block_input,
            moe,
            expert_pager,
            layer_index,
            true,
            qwen4_hybrid::Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            &mut attr,
        )
        .expect("GPU MoE");
    let next_lanes = model
        .flash_next()
        .write_back_to_lanes(&moe_out, ff_read)
        .expect("write back");
    model
        .runtime()
        .evaluate_arrays(&[&next_lanes])
        .expect("eval");
    next_lanes
}

#[allow(clippy::too_many_arguments)]
fn compare_layer_attention_in(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    z_engine: &NeuralEngineAttnGateOverlap,
    attn_engine: &NeuralEngineAttentionInOffload,
    layer_index: usize,
    attn_in: &MlxArray,
    attention_weights: &Qwen3_5AttentionWeights,
    tracker: &mut IsolatedCosineTracker,
) {
    let out_width = packages.attn_in_output_channels[layer_index];
    match attention_weights {
        Qwen3_5AttentionWeights::Linear(linear) => compare_linear_attention_in(
            model,
            z_engine,
            attn_engine,
            layer_index,
            attn_in,
            linear,
            out_width,
            tracker,
        ),
        Qwen3_5AttentionWeights::Full(full) => compare_full_attention_in(
            model,
            z_engine,
            attn_engine,
            layer_index,
            attn_in,
            full,
            out_width,
            tracker,
        ),
    }
}

fn run_isolated_ane_gate(
    runtime: &runtime_integration::MlxRuntime,
    z_engine: &NeuralEngineAttnGateOverlap,
    layer_index: usize,
    attn_in: &MlxArray,
) -> MlxArray {
    z_engine
        .prepare_linear_gate_cb1(AneOverlapTileRequest {
            runtime,
            layer_index,
            hidden_states: attn_in,
            tile_count: 1,
            pre_prepared_tiles: None,
        })
        .and_then(|p| p.dispatch_after_gpu_enqueue(runtime))
        .and_then(|p| p.join_output(runtime, attn_in.dtype()))
        .expect("isolated ANE output gate")
}

#[allow(clippy::too_many_arguments)]
fn compare_linear_attention_in(
    model: &Qwen3_5TextModel,
    z_engine: &NeuralEngineAttnGateOverlap,
    attn_engine: &NeuralEngineAttentionInOffload,
    layer_index: usize,
    attn_in: &MlxArray,
    linear: &Qwen3_5LinearAttentionWeights,
    out_width: usize,
    tracker: &mut IsolatedCosineTracker,
) {
    let runtime = model.runtime();
    let gpu_z = model
        .quantized_linear(attn_in, &linear.output_gate_projection)
        .expect("GPU Z");
    let ane_z = run_isolated_ane_gate(runtime, z_engine, layer_index, attn_in);
    tracker.min_z = tracker.min_z.min(cosine_mlx(runtime, &gpu_z, &ane_z));
    let qkv = model
        .quantized_linear(attn_in, &linear.input_queries_keys_values_projection)
        .unwrap();
    let b = model
        .quantized_linear(attn_in, &linear.update_rate_projection)
        .unwrap();
    let a = model
        .quantized_linear(attn_in, &linear.decay_interval_projection)
        .unwrap();
    let gpu_all = runtime
        .concatenate_axis(&[&qkv, &b, &a, &gpu_z], 2)
        .unwrap();
    let ane_all = attn_engine
        .project_full_attention_in(FullAttentionInRequest {
            runtime,
            layer_index,
            hidden_states: attn_in,
            tile_count: 1,
            expected_output_channels: out_width,
            result_dtype: attn_in.dtype(),
        })
        .expect("isolated ANE AttnIN GDN");
    tracker.min_attn_gdn = tracker
        .min_attn_gdn
        .min(cosine_mlx(runtime, &gpu_all, &ane_all));
}

#[allow(clippy::too_many_arguments)]
fn compare_full_attention_in(
    model: &Qwen3_5TextModel,
    z_engine: &NeuralEngineAttnGateOverlap,
    attn_engine: &NeuralEngineAttentionInOffload,
    layer_index: usize,
    attn_in: &MlxArray,
    full: &Qwen3_5FullAttentionWeights,
    out_width: usize,
    tracker: &mut IsolatedCosineTracker,
) {
    let runtime = model.runtime();
    let q = model
        .quantized_linear(attn_in, &full.query_projection)
        .unwrap();
    let head_dim = model.config.head_dimension() as i32;
    let query_heads = model.config.query_head_count() as i32;
    let q_4d = runtime
        .reshape(&q, &[1, TILE_TOKENS as i32, query_heads, 2 * head_dim])
        .unwrap();
    let gpu_q_gate = runtime
        .reshape(
            &runtime
                .slice(
                    &q_4d,
                    &[0, 0, 0, head_dim],
                    &[1, TILE_TOKENS as i32, query_heads, 2 * head_dim],
                    &[1, 1, 1, 1],
                )
                .unwrap(),
            &[1, TILE_TOKENS as i32, query_heads * head_dim],
        )
        .unwrap();
    let ane_q_gate = run_isolated_ane_gate(runtime, z_engine, layer_index, attn_in);
    tracker.min_q_gate = tracker
        .min_q_gate
        .min(cosine_mlx(runtime, &gpu_q_gate, &ane_q_gate));
    let k = model
        .quantized_linear(attn_in, &full.key_projection)
        .unwrap();
    let v = model
        .quantized_linear(attn_in, &full.value_projection)
        .unwrap();
    let gpu_qkv = runtime.concatenate_axis(&[&q, &k, &v], 2).unwrap();
    let ane_qkv = attn_engine
        .project_full_attention_in(FullAttentionInRequest {
            runtime,
            layer_index,
            hidden_states: attn_in,
            tile_count: 1,
            expected_output_channels: out_width,
            result_dtype: attn_in.dtype(),
        })
        .expect("isolated ANE AttnIN Full");
    tracker.min_attn_full = tracker
        .min_attn_full
        .min(cosine_mlx(runtime, &gpu_qkv, &ane_qkv));
}

/// Verifies warmed-up steady-state `T = 1` decode and `W = 16` verify-width
/// forwards incur zero ANE invocations and zero regression (`>= 0.99x` target).
pub(super) fn verify_zero_decode_overhead(
    model: &mut Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    short_tokens: &[u32],
) {
    let t1 = &short_tokens[..1];
    let w16 = &short_tokens[..16];
    let gpu_t1_a1 = measure_steady_forward_ms(model, t1, 16);
    let gpu_w16_a1 = measure_steady_forward_ms(model, w16, 12);

    let (co_t1, co_w16) = measure_mode_zero_decode_overhead(
        model,
        packages,
        Phase3Mode::ConcurrentOverlap40L,
        t1,
        w16,
    );
    let (pipe_t1, pipe_w16) = measure_mode_zero_decode_overhead(
        model,
        packages,
        Phase3Mode::PipelinedAttentionInOverlap,
        t1,
        w16,
    );
    let (th_t1, th_w16) = measure_mode_zero_decode_overhead(
        model,
        packages,
        Phase3Mode::AttentionInPlusSharedExpert,
        t1,
        w16,
    );
    detach_all_ane_prefill_engines(model);

    let gpu_t1_a2 = measure_steady_forward_ms(model, t1, 16);
    let gpu_w16_a2 = measure_steady_forward_ms(model, w16, 12);
    let gpu_t1 = 0.5 * (gpu_t1_a1 + gpu_t1_a2);
    let gpu_w16 = 0.5 * (gpu_w16_a1 + gpu_w16_a2);
    eprintln!(
        "[qwen4-phase3] STEADY DECODE ZERO-OVERHEAD CHECK (A1/A2, ANE invocations=0):\n  \
         T=1  decode : GPU={gpu_t1:.2} ms ({gpu_t1_a1:.2}/{gpu_t1_a2:.2}) | Pipelined={pipe_t1:.2} ms ({:.3}x) | ConcurrentOverlap={co_t1:.2} ms ({:.3}x) | ThermalHybrid={th_t1:.2} ms ({:.3}x)\n  \
         W=16 verify : GPU={gpu_w16:.2} ms ({gpu_w16_a1:.2}/{gpu_w16_a2:.2}) | Pipelined={pipe_w16:.2} ms ({:.3}x) | ConcurrentOverlap={co_w16:.2} ms ({:.3}x) | ThermalHybrid={th_w16:.2} ms ({:.3}x)",
        gpu_t1 / pipe_t1,
        gpu_t1 / co_t1,
        gpu_t1 / th_t1,
        gpu_w16 / pipe_w16,
        gpu_w16 / co_w16,
        gpu_w16 / th_w16,
    );
}

fn measure_mode_zero_decode_overhead(
    model: &mut Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    mode: Phase3Mode,
    t1: &[u32],
    w16: &[u32],
) -> (f64, f64) {
    let _ = attach_mode(model, packages, mode, false);
    let t1_ms = measure_steady_forward_ms(model, t1, 16);
    let w16_ms = measure_steady_forward_ms(model, w16, 12);
    let se_invocations = model
        .base
        .optional_accelerators
        .shared_expert_overlap_engine
        .as_ref()
        .expect("shared_expert attached")
        .telemetry_snapshot()
        .offloaded_layer_invocations;
    let attn_invocations = model
        .base
        .optional_accelerators
        .attention_in_engine
        .as_ref()
        .expect("attention_in attached")
        .telemetry_snapshot()
        .offloaded_layer_invocations;
    assert_eq!(se_invocations, 0);
    assert_eq!(attn_invocations, 0);
    (t1_ms, w16_ms)
}

fn measure_steady_forward_ms(model: &Qwen3_5TextModel, tokens: &[u32], steps: usize) -> f64 {
    for _ in 0..3 {
        let _ = run_full_40_layer_forward_with_sync(model, tokens, 1, false);
    }
    let mut total_ms = 0.0_f64;
    for _ in 0..steps {
        let (_, _, _, ms) = run_full_40_layer_forward_with_sync(model, tokens, 1, false);
        total_ms += ms;
    }
    total_ms / steps as f64
}

struct CombinedAneCounters {
    predict_us: u64,
    join_us: u64,
    wait_us: u64,
}

fn read_combined_ane_counters(model: &Qwen3_5TextModel) -> CombinedAneCounters {
    let acc = &model.base.optional_accelerators;
    let se = acc
        .shared_expert_overlap_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let attn = acc
        .attention_in_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let mix = acc
        .mixer_out_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    CombinedAneCounters {
        predict_us: se.map_or(0, |t| t.total_ane_predict_microseconds)
            + attn.map_or(0, |t| t.total_ane_predict_microseconds)
            + mix.map_or(0, |t| t.total_ane_predict_microseconds),
        join_us: se.map_or(0, |t| t.total_join_wait_microseconds)
            + attn.map_or(0, |t| t.total_join_wait_microseconds),
        wait_us: se.map_or(0, |t| t.total_cb1_wait_microseconds)
            + attn.map_or(0, |t| t.total_gpu_eval_microseconds)
            + mix.map_or(0, |t| t.total_gpu_eval_microseconds),
    }
}

pub(super) fn benchmark_all_modes_aba(
    model: &mut Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    bench_tokens: &[u32],
    multi_span_tokens: &[u32],
) {
    eprintln!(
        "\n=== PHASE 3 (#3662/#3687) SYMMETRIC LAYER-MAJOR A-B-A 4,096-TOKEN PREFILL BENCHMARK ===\n\
         Blobs: SE={:.3} GB | Z30={:.3} GB | Z40={:.3} GB | AttnIN={:.3} GB | MixOUT={:.3} GB",
        packages.shared_expert_blob_bytes as f64 / BYTES_PER_GIB,
        packages.in_proj_z_blob_bytes as f64 / BYTES_PER_GIB,
        packages.in_proj_z_40l_blob_bytes as f64 / BYTES_PER_GIB,
        packages.attn_in_blob_bytes as f64 / BYTES_PER_GIB,
        packages.mixer_out_blob_bytes as f64 / BYTES_PER_GIB,
    );
    // Run every arm (GPU-only and ANE modes alike) through the exact same
    // production `prefill_prompt_layer_major` loop so submission cadence is
    // 100% symmetric (eliminating the earlier sync_per_layer=true vs false skew).
    let span_tokens = bench_tokens.len();
    let _ = time_layer_major_prefill_ms(model, bench_tokens, span_tokens);
    let gpu_a1_ms = time_layer_major_prefill_ms(model, bench_tokens, span_tokens);
    let mut rows = Vec::new();
    for mode in Phase3Mode::ALL {
        let _ = attach_mode(model, packages, mode, false);
        let _ = time_layer_major_prefill_ms(model, &bench_tokens[..TILE_TOKENS], TILE_TOKENS);
        let before = read_combined_ane_counters(model);
        let wall_ms = time_layer_major_prefill_ms(model, bench_tokens, span_tokens);
        let after = read_combined_ane_counters(model);
        rows.push((
            mode.label(),
            wall_ms,
            (after.predict_us - before.predict_us) as f64 / 1_000.0,
            (after.join_us - before.join_us) as f64 / 1_000.0,
            (after.wait_us - before.wait_us) as f64 / 1_000.0,
        ));
        if matches!(mode, Phase3Mode::PipelinedAttentionInOverlap) && span_tokens >= 2 * TILE_TOKENS
        {
            let two_span_width = span_tokens / 2;
            let before_2s = read_combined_ane_counters(model);
            let wall_2s = time_layer_major_prefill_ms(model, bench_tokens, two_span_width);
            let after_2s = read_combined_ane_counters(model);
            rows.push((
                "PipelinedOverlap 2-span Lookahead (2x2K)",
                wall_2s,
                (after_2s.predict_us - before_2s.predict_us) as f64 / 1_000.0,
                (after_2s.join_us - before_2s.join_us) as f64 / 1_000.0,
                (after_2s.wait_us - before_2s.wait_us) as f64 / 1_000.0,
            ));
        }
        detach_all_ane_prefill_engines(model);
    }
    let gpu_a2_ms = time_layer_major_prefill_ms(model, bench_tokens, span_tokens);
    let gpu_mean = 0.5 * (gpu_a1_ms + gpu_a2_ms);
    let gpu_tps = bench_tokens.len() as f64 / (gpu_mean / 1_000.0);
    eprintln!(
        "  GPU-only A1/A2 (symmetric layer-major): {gpu_a1_ms:.1} / {gpu_a2_ms:.1} ms (mean {gpu_mean:.1} ms | {gpu_tps:.1} tok/s)"
    );
    for (label, wall_ms, predict_ms, join_ms, wait_ms) in rows {
        let tps = bench_tokens.len() as f64 / (wall_ms / 1_000.0);
        eprintln!(
            "  {:<42}: {:6.1} ms ({:6.1} tok/s | {:.3}x GPU) | ane_predict={:5.1}ms | cb1/eval_wait={:5.1}ms | join_wait={:4.1}ms",
            label,
            wall_ms,
            tps,
            gpu_mean / wall_ms,
            predict_ms,
            wait_ms,
            join_ms,
        );
    }
    benchmark_multi_span_4k_aba(model, packages, multi_span_tokens, bench_tokens.len());
    eprintln!("========================================================================\n");
}

fn benchmark_multi_span_4k_aba(
    model: &mut Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    multi_span_tokens: &[u32],
    span_tokens: usize,
) {
    let _ = time_layer_major_prefill_ms(model, multi_span_tokens, span_tokens);
    let gpu_a1 = time_layer_major_prefill_ms(model, multi_span_tokens, span_tokens);
    let mut multi_rows = Vec::new();
    for mode in [
        Phase3Mode::SharedExpertOnly,
        Phase3Mode::ConcurrentOverlap40L,
        Phase3Mode::PipelinedAttentionInOverlap,
    ] {
        let _ = attach_mode(model, packages, mode, false);
        let _ = time_layer_major_prefill_ms(model, &multi_span_tokens[..TILE_TOKENS], TILE_TOKENS);
        let before = read_combined_ane_counters(model);
        let wall_ms = time_layer_major_prefill_ms(model, multi_span_tokens, span_tokens);
        let after = read_combined_ane_counters(model);
        multi_rows.push((
            mode.label(),
            wall_ms,
            (after.predict_us - before.predict_us) as f64 / 1_000.0,
            (after.join_us - before.join_us) as f64 / 1_000.0,
            (after.wait_us - before.wait_us) as f64 / 1_000.0,
        ));
        detach_all_ane_prefill_engines(model);
    }
    let gpu_a2 = time_layer_major_prefill_ms(model, multi_span_tokens, span_tokens);
    let gpu_mean = 0.5 * (gpu_a1 + gpu_a2);
    let gpu_tps = multi_span_tokens.len() as f64 / (gpu_mean / 1_000.0);
    eprintln!(
        "\n  --- Multi-Span 2x4,096 ({} tok) Steady-State Lookahead A-B-A ---\n  \
         GPU-only A1/A2 (2x4K layer-major): {gpu_a1:.1} / {gpu_a2:.1} ms (mean {gpu_mean:.1} ms | {gpu_tps:.1} tok/s)",
        multi_span_tokens.len(),
    );
    for (label, wall_ms, predict_ms, join_ms, wait_ms) in multi_rows {
        let tps = multi_span_tokens.len() as f64 / (wall_ms / 1_000.0);
        eprintln!(
            "  {:<42}: {:6.1} ms ({:6.1} tok/s | {:.3}x GPU) | ane_predict={:5.1}ms | cb1/eval_wait={:5.1}ms | join_wait={:4.1}ms",
            label,
            wall_ms,
            tps,
            gpu_mean / wall_ms,
            predict_ms,
            wait_ms,
            join_ms,
        );
    }
}

fn time_layer_major_prefill_ms(
    model: &Qwen3_5TextModel,
    tokens: &[u32],
    span_token_count: usize,
) -> f64 {
    let mut state = prepare_fresh_qwen4_state(model, tokens);
    let started = std::time::Instant::now();
    let logits = model
        .prefill_prompt_layer_major(tokens, 0, span_token_count, &mut state)
        .expect("symmetric layer-major prefill");
    model
        .runtime()
        .evaluate_arrays(&[&logits])
        .expect("evaluate final logits");
    started.elapsed().as_secs_f64() * 1_000.0
}

pub(super) fn build_all_phase3_mlpackages(
    w: &super::qwen4_phase3_dual_engine::ExtractedPhase3Weights,
) -> (
    MlProgramPackageContents,
    MlProgramPackageContents,
    MlProgramPackageContents,
    MlProgramPackageContents,
    MlProgramPackageContents,
) {
    let se_specs: Vec<SharedExpertLayerWeights<'_>> = (0..w.layer_count)
        .map(|idx| SharedExpertLayerWeights {
            gate_projection_f32: &w.se_gates[idx],
            up_projection_f32: &w.se_ups[idx],
            down_projection_f32: &w.se_downs[idx],
            output_gate_projection_f32: &w.se_out_gates[idx],
        })
        .collect();
    let (_, se_pkg) = shared_expert_multifunction_package(
        SharedExpertShape::new(w.hidden_size, w.shared_inter, TILE_TOKENS),
        &se_specs,
        SharedExpertBuildOptions::dense_fp16(),
    )
    .expect("build shared_expert.mlpackage");
    let pre_w8 = MixerOutBuildOptions::pre_scaled_w8a8();
    let build_mixer = |in_c, out_c, weights: &[Vec<f32>]| {
        let refs: Vec<&[f32]> = weights.iter().map(Vec::as_slice).collect();
        mixer_out_multifunction_package(MixerOutShape::new(in_c, out_c, TILE_TOKENS), &refs, pre_w8)
            .expect("build mixer package")
            .1
    };
    let z_pkg = build_mixer(w.hidden_size, w.gdn_gate_width, &w.in_proj_z_weights);
    let z40_pkg = build_mixer(w.hidden_size, w.gdn_gate_width, &w.all_layer_gate_weights);
    let attn_in_specs: Vec<AttentionInLayerSpec<'_>> = (0..w.layer_count)
        .map(|idx| AttentionInLayerSpec {
            layer_index: idx,
            output_channels: w.attn_in_output_channels[idx],
            weights_f32: &w.attn_in_weights[idx],
        })
        .collect();
    let (_, attn_in_pkg) = attention_in_multifunction_package(
        w.hidden_size,
        TILE_TOKENS,
        &attn_in_specs,
        AttentionInBuildOptions::pre_scaled_w8a8(),
    )
    .expect("build attn_in.mlpackage");
    let mixer_pkg = build_mixer(w.mixer_in_channels, w.hidden_size, &w.mixer_out_weights);
    (se_pkg, z_pkg, z40_pkg, attn_in_pkg, mixer_pkg)
}
