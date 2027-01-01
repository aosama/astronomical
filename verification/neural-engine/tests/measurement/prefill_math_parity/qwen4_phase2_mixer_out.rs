//! Phase 2 (#3661) real-checkpoint Qwen4-35B-A3B `Mixer OUT` (`4,096 -> 2,048`)
//! Thermal Offload Mode proof on Apple Silicon:
//! 1. Builds, compiles, warm-loads, and verifies (`off_ane == 0`, `gpu == 0`)
//!    one 40-layer multifunction `mixer_out.mlpackage` across `T = 512` `DynW8`,
//!    `T = 1024` `DynW8`, and `T = 512` `DenseFp16` (control), measuring disk
//!    size, cold compile time, warm load time, and wired memory delta.
//! 2. Runs a full 40-layer chained Qwen4-35B-A3B forward on
//!    `synthetic_coding_fixture.txt` (`T = 512`) comparing pure GPU against
//!    fail-closed ANE `DynW8` and `FP16` control (hidden cosine, raw tail-logit
//!    cosine, `non_finite == 0`, and 32-position greedy argmax contract).
//! 3. Runs a same-sitting A-B-A `4,096`-token prefill chunk timing comparing
//!    pure GPU vs ANE `T = 512` (8 tiles) vs ANE `T = 1024` (4 tiles).

use std::path::{Path, PathBuf};
use std::time::Instant;

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use model_primitives::PerformanceAttribution;
use neural_engine::core_ml::{compile_model_to, system_wired_bytes};
use neural_engine::documents::mixer_out::{
    MixerOutBuildOptions, MixerOutShape, mixer_out_multifunction_package,
};
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::w8a8_linear_projection::{
    DEFAULT_CONTRACTION_PART_WIDTH, LinearProjectionEncoding,
};
use qwen4_hybrid::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AttentionWeights;
use qwen4_hybrid::qwen3_5_core::neural_engine::neural_engine_mixer_out_offload::NeuralEngineMixerOutOffload;
use qwen4_hybrid::qwen4_exp::layer_weights::flash_next_layer_weights;
use qwen4_hybrid::qwen4_exp::request_state::layer_and_qwen4_exp_state;
use qwen4_hybrid::{LaneMixingLayerInputs, Qwen3_5MoEPagedExecutionMode, Qwen3_5TextModel};

use super::qwen4_phase0_model::{
    compute_final_mixed_and_tail_logits, dequantize_projection_f32, embed_initial_lanes,
    encode_coding_fixture_tokens, load_qwen4_audit_model, prepare_fresh_qwen4_state,
};
use super::qwen4_phase0_stats::{ChainedVerdictSummary, report_greedy_near_tie_contract};

const BYTES_PER_GIB: f64 = 1_073_741_824.0;
const PARITY_TOKEN_COUNT: usize = 512;
const CHUNK_BENCH_TOKEN_COUNT: usize = 4_096;
const TAIL_LOGIT_POSITIONS: usize = 32;

struct CompiledMixerOutVariant {
    label: &'static str,
    shape: MixerOutShape,
    layer_count: usize,
    is_pre_scaled_w8a8: bool,
    compiled_path: PathBuf,
    weight_blob_bytes: usize,
    compile_seconds: f64,
}

pub(super) fn run_qwen4_phase2_mixer_out_proof(scratch_directory: &Path) {
    let mut loaded = load_qwen4_audit_model();
    let layer_count = loaded.model.config.layer_count() as usize;
    eprintln!(
        "[qwen4-phase2] Loaded real Qwen4 ({layer_count} layers, hidden={}) for Mixer OUT proof",
        loaded.model.config.hidden_size()
    );
    let variants = build_phase2_variants(&loaded.model, layer_count, scratch_directory);
    let parity_tokens = encode_coding_fixture_tokens(&loaded.tokenizer, PARITY_TOKEN_COUNT);
    let (gpu_hidden, gpu_logits, vocab_size, gpu_parity_ms) =
        run_full_40_layer_forward(&loaded.model, &parity_tokens, TAIL_LOGIT_POSITIONS);
    eprintln!(
        "[qwen4-phase2] GPU reference (T={PARITY_TOKEN_COUNT}): {gpu_parity_ms:.1} ms ({:.1} tok/s)",
        PARITY_TOKEN_COUNT as f64 / (gpu_parity_ms / 1_000.0)
    );
    for variant in [
        &variants.fp16_512,
        &variants.dyn_512,
        &variants.prescaled_512,
    ] {
        verify_variant_chained_parity(
            &mut loaded.model,
            variant,
            &parity_tokens,
            &gpu_hidden,
            &gpu_logits,
            vocab_size,
        );
    }
    // Enable production shared-input projection fusion for realistic 4,096-token
    // A-B-A prefill wall-clock benchmarking.
    let _ = loaded.model.fuse_shared_input_projections();
    let bench_tokens = encode_coding_fixture_tokens(&loaded.tokenizer, CHUNK_BENCH_TOKEN_COUNT);
    benchmark_chunk_aba(
        &mut loaded.model,
        &bench_tokens,
        &[
            &variants.dyn_512,
            &variants.prescaled_512,
            &variants.prescaled_1024,
        ],
    );
}

struct Phase2CompiledVariants {
    dyn_512: CompiledMixerOutVariant,
    prescaled_512: CompiledMixerOutVariant,
    prescaled_1024: CompiledMixerOutVariant,
    fp16_512: CompiledMixerOutVariant,
}

fn build_phase2_variants(
    model: &Qwen3_5TextModel,
    layer_count: usize,
    scratch_directory: &Path,
) -> Phase2CompiledVariants {
    let (layer_weights, input_channels, output_channels) =
        extract_all_mixer_out_weights(model, layer_count);
    let weight_refs: Vec<&[f32]> = layer_weights.iter().map(Vec::as_slice).collect();
    eprintln!(
        "[qwen4-phase2] Extracted {layer_count} Mixer OUT matrices ({input_channels} -> {output_channels})"
    );
    Phase2CompiledVariants {
        dyn_512: compile_variant(
            scratch_directory,
            "dynw8_t512",
            "DynW8 T=512",
            MixerOutShape::new(input_channels, output_channels, 512),
            &weight_refs,
            LinearProjectionEncoding::DynamicW8A8,
        ),
        prescaled_512: compile_variant(
            scratch_directory,
            "prescaledw8_t512",
            "PreW8 T=512",
            MixerOutShape::new(input_channels, output_channels, 512),
            &weight_refs,
            LinearProjectionEncoding::PreScaledW8A8,
        ),
        prescaled_1024: compile_variant(
            scratch_directory,
            "prescaledw8_t1024",
            "PreW8 T=1024",
            MixerOutShape::new(input_channels, output_channels, 1_024),
            &weight_refs,
            LinearProjectionEncoding::PreScaledW8A8,
        ),
        fp16_512: compile_variant(
            scratch_directory,
            "fp16_t512",
            "FP16-Control T=512",
            MixerOutShape::new(input_channels, output_channels, 512),
            &weight_refs,
            LinearProjectionEncoding::DenseFp16,
        ),
    }
}

fn extract_all_mixer_out_weights(
    model: &Qwen3_5TextModel,
    layer_count: usize,
) -> (Vec<Vec<f32>>, usize, usize) {
    let mut weights = Vec::with_capacity(layer_count);
    let mut input_channels = 0_usize;
    let mut output_channels = 0_usize;
    for layer_index in 0..layer_count {
        let guard = model
            .forward_layer_weights(layer_index)
            .expect("load layer weights");
        let out_proj = match &guard.decoder_layer_weights().attention_weights {
            Qwen3_5AttentionWeights::Linear(linear) => &linear.output_projection,
            Qwen3_5AttentionWeights::Full(full) => &full.output_projection,
        };
        let (matrix_f32, out_c, in_c) = dequantize_projection_f32(model.runtime(), out_proj);
        input_channels = in_c;
        output_channels = out_c;
        weights.push(matrix_f32);
    }
    (weights, input_channels, output_channels)
}

fn compile_variant(
    scratch_directory: &Path,
    stem: &str,
    label: &'static str,
    shape: MixerOutShape,
    weight_refs: &[&[f32]],
    encoding: LinearProjectionEncoding,
) -> CompiledMixerOutVariant {
    let build_started = Instant::now();
    let (_interfaces, package_contents) = mixer_out_multifunction_package(
        shape,
        weight_refs,
        MixerOutBuildOptions {
            encoding,
            contraction_part_width: DEFAULT_CONTRACTION_PART_WIDTH,
        },
    )
    .expect("build multifunction Mixer OUT package");
    let weight_blob_bytes = package_contents.weight_blob_file.len();
    let package_path =
        write_named_ml_package(scratch_directory, stem, &package_contents).expect("write package");
    let compile_started = Instant::now();
    let compiled_path = scratch_directory.join(format!("{stem}.mlmodelc"));
    compile_model_to(&package_path, &compiled_path).expect("compile multifunction Mixer OUT");
    let compile_seconds = compile_started.elapsed().as_secs_f64();
    eprintln!(
        "[qwen4-phase2] Built {label}: blob={:.3} GB | write={:.2}s | cold_compile={compile_seconds:.2}s",
        weight_blob_bytes as f64 / BYTES_PER_GIB,
        build_started.elapsed().as_secs_f64() - compile_seconds,
    );
    CompiledMixerOutVariant {
        label,
        shape,
        layer_count: weight_refs.len(),
        is_pre_scaled_w8a8: encoding == LinearProjectionEncoding::PreScaledW8A8,
        compiled_path,
        weight_blob_bytes,
        compile_seconds,
    }
}

fn load_and_verify_all_40_layers(
    runtime: &runtime_integration::MlxRuntime,
    variant: &CompiledMixerOutVariant,
) -> (NeuralEngineMixerOutOffload, f64, i64) {
    let wired_before = system_wired_bytes() as i64;
    let load_started = Instant::now();
    let offload = NeuralEngineMixerOutOffload::open_compiled(
        runtime,
        variant.compiled_path.clone(),
        variant.shape,
        variant.layer_count,
        variant.is_pre_scaled_w8a8,
        true,
    )
    .expect("open Mixer OUT offload");
    offload.load_all_layers().expect("warm load all 40 layers");
    let load_seconds = load_started.elapsed().as_secs_f64();
    let wired_after = system_wired_bytes() as i64;

    let mut total_off_ane = 0_usize;
    let mut total_gpu_layers = 0_usize;
    for layer_index in 0..variant.layer_count {
        let (off_ane, has_gpu) = offload
            .verify_layer_placement(layer_index)
            .expect("verify placement");
        total_off_ane += off_ane;
        if has_gpu {
            total_gpu_layers += 1;
        }
    }
    eprintln!(
        "[qwen4-phase2] Verified {} (40L): warm_load={load_seconds:.2}s | wired_delta={:+.3} GB | off_ane={total_off_ane} | gpu_layers={total_gpu_layers}",
        variant.label,
        (wired_after - wired_before) as f64 / BYTES_PER_GIB,
    );
    assert_eq!(
        total_off_ane, 0,
        "fail-closed: all 40 layers must run 100% on ANE"
    );
    assert_eq!(
        total_gpu_layers, 0,
        "fail-closed: zero GPU ops allowed in ANE package"
    );
    (offload, load_seconds, wired_after - wired_before)
}

fn verify_variant_chained_parity(
    model: &mut Qwen3_5TextModel,
    variant: &CompiledMixerOutVariant,
    parity_tokens: &[u32],
    gpu_hidden: &[f32],
    gpu_logits: &[f32],
    vocab_size: usize,
) {
    let (offload, load_seconds, _wired_delta) =
        load_and_verify_all_40_layers(model.runtime(), variant);
    model.base.optional_accelerators.mixer_out_engine = Some(Box::new(offload));
    let (ane_hidden, ane_logits, _ane_vocab, ane_ms) =
        run_full_40_layer_forward(model, parity_tokens, TAIL_LOGIT_POSITIONS);
    let telemetry = model
        .base
        .optional_accelerators
        .mixer_out_engine
        .as_ref()
        .expect("mixer_out_engine attached")
        .telemetry_snapshot();
    model.base.optional_accelerators.mixer_out_engine = None;

    assert_eq!(
        telemetry.offloaded_layer_invocations, variant.layer_count as u64,
        "every decoder layer must execute Mixer OUT on ANE"
    );
    let ane_predict_ms = telemetry.total_ane_predict_microseconds as f64 / 1_000.0;
    let handoff_ms = telemetry.total_handoff_microseconds as f64 / 1_000.0;
    eprintln!(
        "[qwen4-phase2] {} (T={PARITY_TOKEN_COUNT}): wall={ane_ms:.1} ms | ane_predict={ane_predict_ms:.2} ms ({:.2} ms/L) | handoff_total={handoff_ms:.2} ms ({:.2} ms/L)",
        variant.label,
        ane_predict_ms / variant.layer_count as f64,
        handoff_ms / variant.layer_count as f64,
    );
    assert_chained_parity_and_report(
        gpu_hidden,
        gpu_logits,
        &ane_hidden,
        &ane_logits,
        vocab_size,
        ane_predict_ms,
        variant.compile_seconds + load_seconds,
    );
}

pub(super) fn assert_chained_parity_and_report(
    gpu_hidden: &[f32],
    gpu_logits: &[f32],
    ane_hidden: &[f32],
    ane_logits: &[f32],
    vocab_size: usize,
    total_ane_eval_ms: f64,
    total_compile_load_s: f64,
) {
    assert_eq!(
        ane_hidden.iter().filter(|v| !v.is_finite()).count(),
        0,
        "non-finite hidden states"
    );
    assert_eq!(
        ane_logits.iter().filter(|v| !v.is_finite()).count(),
        0,
        "non-finite tail logits"
    );
    let hidden_cmp = compare_values(gpu_hidden, ane_hidden).expect("hidden comparison");
    let logit_cmp = compare_values(gpu_logits, ane_logits).expect("logit comparison");
    report_greedy_near_tie_contract(
        gpu_logits,
        ane_logits,
        ChainedVerdictSummary {
            positions: TAIL_LOGIT_POSITIONS,
            vocab_size,
            hidden_cosine: hidden_cmp.cosine_similarity,
            logit_cosine: logit_cmp.cosine_similarity,
            max_logit_diff: logit_cmp.maximum_absolute_error,
            worst_layer_se: (0, hidden_cmp.cosine_similarity),
            total_ane_eval_ms,
            total_compile_load_s,
        },
    );
}

struct ChunkVariantTiming {
    label: &'static str,
    chunk_ms: f64,
    gpu_eval_ms: f64,
    write_in_ms: f64,
    predict_ms: f64,
    read_out_ms: f64,
    handoff_ms: f64,
}

fn benchmark_chunk_aba(
    model: &mut Qwen3_5TextModel,
    bench_tokens: &[u32],
    variants: &[&CompiledMixerOutVariant],
) {
    eprintln!(
        "\n=== PHASE 2 A-B-A 4,096-TOKEN PREFILL BENCHMARK (blob={:.3} GB) ===",
        variants[0].weight_blob_bytes as f64 / BYTES_PER_GIB
    );
    // Warmup GPU pass.
    let _ = run_full_40_layer_forward_with_sync(model, bench_tokens, 1, true);

    let (_, _, _, gpu_a1_ms) = run_full_40_layer_forward_with_sync(model, bench_tokens, 1, true);
    let mut results = Vec::with_capacity(variants.len());
    for variant in variants {
        results.push(time_chunk_with_variant(model, bench_tokens, variant));
    }
    let (_, _, _, gpu_a2_ms) = run_full_40_layer_forward_with_sync(model, bench_tokens, 1, true);

    let gpu_mean_ms = 0.5 * (gpu_a1_ms + gpu_a2_ms);
    let gpu_tps = CHUNK_BENCH_TOKEN_COUNT as f64 / (gpu_mean_ms / 1_000.0);
    eprintln!(
        "  GPU-only A1/A2 (PromptLayer sync): {gpu_a1_ms:.1} / {gpu_a2_ms:.1} ms (mean {gpu_mean_ms:.1} ms | {gpu_tps:.1} tok/s)"
    );
    for result in &results {
        let tps = CHUNK_BENCH_TOKEN_COUNT as f64 / (result.chunk_ms / 1_000.0);
        eprintln!(
            "  ANE {:<12}: {:.1} ms ({tps:.1} tok/s | {:.3}x GPU) | eval={:.1}ms write={:.1}ms predict={:.1}ms ({:.2}ms/L) read={:.1}ms handoff={:.1}ms",
            result.label,
            result.chunk_ms,
            gpu_mean_ms / result.chunk_ms,
            result.gpu_eval_ms,
            result.write_in_ms,
            result.predict_ms,
            result.predict_ms / 40.0,
            result.read_out_ms,
            result.handoff_ms,
        );
    }
    eprintln!("========================================================================\n");
}

fn time_chunk_with_variant(
    model: &mut Qwen3_5TextModel,
    bench_tokens: &[u32],
    variant: &CompiledMixerOutVariant,
) -> ChunkVariantTiming {
    let (offload, _load_s, _wired) = load_and_verify_all_40_layers(model.runtime(), variant);
    model.base.optional_accelerators.mixer_out_engine = Some(Box::new(offload));
    // Minimal warmup pass so ANE clocks and IOSurfaces are hot.
    // Note: ANE Mixer OUT already evaluates mid-layer once per layer (40 syncs
    // total), so skipping the redundant end-of-layer PromptLayer sync avoids
    // doubling GPU pipeline drains from 40 -> 80 while keeping working buffers
    // bounded to one layer.
    let _ = run_full_40_layer_forward_with_sync(
        model,
        &bench_tokens[..variant.shape.token_count],
        1,
        false,
    );
    let before = model
        .base
        .optional_accelerators
        .mixer_out_engine
        .as_ref()
        .expect("attached")
        .telemetry_snapshot();
    let (_, _, _, chunk_ms) = run_full_40_layer_forward_with_sync(model, bench_tokens, 1, false);
    let after = model
        .base
        .optional_accelerators
        .mixer_out_engine
        .as_ref()
        .expect("attached")
        .telemetry_snapshot();
    model.base.optional_accelerators.mixer_out_engine = None;

    assert_eq!(
        after.offloaded_layer_invocations - before.offloaded_layer_invocations,
        variant.layer_count as u64
    );
    ChunkVariantTiming {
        label: variant.label,
        chunk_ms,
        gpu_eval_ms: (after.total_gpu_eval_microseconds - before.total_gpu_eval_microseconds)
            as f64
            / 1_000.0,
        write_in_ms: (after.total_write_input_microseconds - before.total_write_input_microseconds)
            as f64
            / 1_000.0,
        predict_ms: (after.total_ane_predict_microseconds - before.total_ane_predict_microseconds)
            as f64
            / 1_000.0,
        read_out_ms: (after.total_read_output_microseconds - before.total_read_output_microseconds)
            as f64
            / 1_000.0,
        handoff_ms: (after.total_handoff_microseconds - before.total_handoff_microseconds) as f64
            / 1_000.0,
    }
}

fn run_full_40_layer_forward(
    model: &Qwen3_5TextModel,
    token_ids: &[u32],
    tail_positions: usize,
) -> (Vec<f32>, Vec<f32>, usize, f64) {
    run_full_40_layer_forward_with_sync(model, token_ids, tail_positions, false)
}

pub(super) fn run_full_40_layer_forward_with_sync(
    model: &Qwen3_5TextModel,
    token_ids: &[u32],
    tail_positions: usize,
    sync_per_layer: bool,
) -> (Vec<f32>, Vec<f32>, usize, f64) {
    let layer_count = model.config.layer_count() as usize;
    let token_count = token_ids.len() as i32;
    let mut decoder_state = prepare_fresh_qwen4_state(model, token_ids);
    let mut lanes = embed_initial_lanes(model, token_ids);
    let mut attribution = PerformanceAttribution::disabled();
    let started = Instant::now();
    for layer_index in 0..layer_count {
        let weights_guard = model
            .forward_layer_weights(layer_index)
            .expect("layer weights");
        let layer_weights = weights_guard.decoder_layer_weights();
        let flash_next = flash_next_layer_weights(layer_weights).expect("Flash-Next layer");
        let (layer_state, qwen4_exp_state) =
            layer_and_qwen4_exp_state(&mut decoder_state, layer_index).expect("layer state");
        lanes = model
            .forward_flash_next_decoder_layer(
                &lanes,
                layer_weights,
                flash_next,
                layer_state,
                LaneMixingLayerInputs {
                    token_count,
                    rope_offset_tokens: 0,
                    layer_index,
                    paged_execution_mode: Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                    request_state: qwen4_exp_state,
                    boundary_checkpoint_collector: None,
                    allow_early_tap_overlap: false,
                },
                &mut attribution,
            )
            .expect("Flash-Next decoder layer");
        if sync_per_layer {
            model
                .runtime()
                .evaluate_arrays(&[&lanes])
                .expect("PromptLayer per-layer eval");
        }
    }
    if !sync_per_layer {
        model
            .runtime()
            .evaluate_arrays(&[&lanes])
            .expect("evaluate final lanes");
    }
    let wall_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let (hidden, logits, vocab_size) =
        compute_final_mixed_and_tail_logits(model, &lanes, token_ids.len(), tail_positions);
    (hidden, logits, vocab_size, wall_ms)
}
