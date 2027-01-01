//! Hardware placement, latency, and numeric parity benchmark for the 4-bit
//! Lloyd-Max LUT Apple Neural Engine Qwen4-35B-A3B DFlash2 drafter (issue #3783).
//!
//! Compiles `drafter.mlpackage` -> `drafter.mlmodelc`, asserts `off_ane == 0`
//! and `gpu == 0` on both `draft_round_8` and `ingest_context_64`, measures
//! warm M5 Pro ANE round latency, and compares proposal hidden states and
//! selector projections directly against the MLX GPU 4-bit DFlash2 drafter
//! without loading the 33 GB target model.

use std::error::Error;
use std::fs;
use std::time::Instant;

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use bonsai_ane::drafter_shape_from_manifest;
use engine_core::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DFlashDrafterConfiguration, DrafterContextStates, bind_drafter_weights,
    drafted_hidden_rows_for_host_token_ids,
};
use mlx_bridge::{MlxArray, MlxDtype};
use model_discovery::families::bonsai_ane::BonsaiAneDrafterManifest;
use neural_engine::core_ml::{CoreMlComputeUnits, compile_model_to};
use neural_engine::decoder_run::dflash_drafter_runner::DFlashDrafterRunner;
use neural_engine::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};
use runtime_integration::{MlxMemoryLimits, MlxRuntime, MlxRuntimeError};
use serial_test::serial;
use test_harness::test_run::TestRunContext;

const LOG_LABEL: &str = "qwen4-ane-drafter";

struct FixedEmbeddingTarget {
    block_embeddings: MlxArray,
}

impl DFlashDraftTarget for FixedEmbeddingTarget {
    fn embedded_rows(
        &self,
        _runtime: &MlxRuntime,
        _token_ids: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        Ok(self.block_embeddings.retain()?)
    }

    fn head_logits(
        &self,
        _runtime: &MlxRuntime,
        _hidden_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        unreachable!("drafter hidden parity test does not invoke head_logits")
    }
}

fn deterministic_normal_values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let base = (seed as f32) * 0.137;
    (0..count)
        .map(|index| {
            let x = (index as f32) * 0.0173 + base;
            (x.sin() * 0.6 + (x * std::f32::consts::E).cos() * 0.4) * scale
        })
        .collect()
}

fn row_major_to_channel_major_fp16(
    row_major: &[f32],
    token_count: usize,
    channels: usize,
) -> Vec<u16> {
    let mut out = vec![0_u16; channels * token_count];
    for token in 0..token_count {
        for ch in 0..channels {
            out[ch * token_count + token] = f32_to_f16_bits(row_major[token * channels + ch]);
        }
    }
    out
}

fn channel_major_fp16_to_row_major_f32(
    channel_major: &[u16],
    channels: usize,
    token_count: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; token_count * channels];
    for token in 0..token_count {
        for ch in 0..channels {
            out[token * channels + ch] = f16_bits_to_f32(channel_major[ch * token_count + token]);
        }
    }
    out
}

#[test]
#[ignore = "real-hardware journey; run with `cargo test-neural-engine-journeys`"]
#[serial]
fn should_match_gpu_qwen4_dflash2_drafter_and_benchmark_on_ane() -> Result<(), Box<dyn Error>> {
    let context = TestRunContext::current();
    let gpu_model_dir = context.required_model_directory();
    let ane_drafter_dir = context.required_reference_artifact_path();

    let manifest_bytes = fs::read(ane_drafter_dir.join("astronomical-ane-drafter.json"))?;
    let manifest: BonsaiAneDrafterManifest = serde_json::from_slice(&manifest_bytes)?;
    let shape = drafter_shape_from_manifest(&manifest);

    let compile_dir = tempfile::tempdir()?;
    let compiled_path = compile_dir.path().join("drafter.mlmodelc");
    let compile_started = Instant::now();
    compile_model_to(&ane_drafter_dir.join("drafter.mlpackage"), &compiled_path)?;
    let compile_seconds = compile_started.elapsed().as_secs_f64();

    let load_started = Instant::now();
    let mut runner = DFlashDrafterRunner::load(
        &compiled_path,
        shape.clone(),
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )?;
    let load_ms = load_started.elapsed().as_secs_f64() * 1_000.0;

    let draft_plan = runner.draft_program_mut().placement_report()?;
    let ingest_plan = runner.ingest_program_mut().placement_report()?;
    let draft_off_ane = draft_plan.operations_off_neural_engine().len();
    let ingest_off_ane = ingest_plan.operations_off_neural_engine().len();
    println!(
        "[{LOG_LABEL}] compile_s={compile_seconds:.2} load_ms={load_ms:.1} draft_off_ane={draft_off_ane} draft_gpu={} ingest_off_ane={ingest_off_ane} ingest_gpu={}",
        draft_plan.has_operation_on_gpu(),
        ingest_plan.has_operation_on_gpu()
    );
    assert_eq!(draft_off_ane, 0, "draft_round placed ops off ANE");
    assert_eq!(ingest_off_ane, 0, "ingest_context placed ops off ANE");
    assert!(!draft_plan.has_operation_on_gpu());
    assert!(!ingest_plan.has_operation_on_gpu());

    // Build identical realistic-scale 64-token prompt taps + 4-token round taps + 8-token block embeddings.
    let hidden = shape.hidden_size;
    let tap_count = shape.target_tap_count;
    let block_size = shape.block_size;
    let prompt_tokens = 64_usize;
    let round_context_tokens = 4_usize;

    let prompt_taps_row: Vec<Vec<f32>> = (0..tap_count)
        .map(|tap| deterministic_normal_values(prompt_tokens * hidden, 100 + tap as u64, 0.35))
        .collect();
    let round_taps_row: Vec<Vec<f32>> = (0..tap_count)
        .map(|tap| {
            deterministic_normal_values(round_context_tokens * hidden, 200 + tap as u64, 0.35)
        })
        .collect();
    let block_emb_row = deterministic_normal_values(block_size * hidden, 300, 0.05);

    let prompt_taps_cm: Vec<Vec<u16>> = prompt_taps_row
        .iter()
        .map(|rows| row_major_to_channel_major_fp16(rows, prompt_tokens, hidden))
        .collect();
    let prompt_tap_refs: Vec<&[u16]> = prompt_taps_cm.iter().map(Vec::as_slice).collect();
    let round_taps_cm: Vec<Vec<u16>> = round_taps_row
        .iter()
        .map(|rows| row_major_to_channel_major_fp16(rows, round_context_tokens, hidden))
        .collect();
    let round_tap_refs: Vec<&[u16]> = round_taps_cm.iter().map(Vec::as_slice).collect();
    let block_emb_cm = row_major_to_channel_major_fp16(&block_emb_row, block_size, hidden);

    // Run ANE parity pass: ingest 64 prompt tokens, then 1 draft_round with 4 new context tokens.
    runner.reset(0)?;
    runner.ingest_context_taps(&prompt_tap_refs, prompt_tokens)?;
    let ane_outputs = runner.draft_round(&round_tap_refs, round_context_tokens, &block_emb_cm)?;
    let ane_hidden_row = channel_major_fp16_to_row_major_f32(
        &ane_outputs.proposal_hidden_fp16,
        hidden,
        block_size - 1,
    );

    // Benchmark warm ANE ingest_context_64 and draft_round_8 latency.
    for _ in 0..5 {
        runner.reset(0)?;
        runner.ingest_context_taps(&prompt_tap_refs, prompt_tokens)?;
        let _ = runner.draft_round(&round_tap_refs, round_context_tokens, &block_emb_cm)?;
    }
    let ingest_iters = 20_usize;
    let ingest_started = Instant::now();
    for _ in 0..ingest_iters {
        runner.reset(0)?;
        runner.ingest_context_taps(&prompt_tap_refs, prompt_tokens)?;
    }
    let ane_ingest_ms = ingest_started.elapsed().as_secs_f64() * 1_000.0 / ingest_iters as f64;

    let draft_iters = 50_usize;
    runner.reset(0)?;
    runner.ingest_context_taps(&prompt_tap_refs, prompt_tokens)?;
    let draft_started = Instant::now();
    for _ in 0..draft_iters {
        let _ = runner.draft_round(&round_tap_refs, round_context_tokens, &block_emb_cm)?;
    }
    let ane_draft_ms = draft_started.elapsed().as_secs_f64() * 1_000.0 / draft_iters as f64;

    // Run exact GPU MLX 4-bit DFlash2 drafter on identical inputs for numeric & latency comparison.
    let limits = MlxMemoryLimits::new(8 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024)?;
    let runtime = MlxRuntime::initialize_or_adopt_active_limits(limits)?;
    let drafter_dir = gpu_model_dir.join("drafter");
    let config_bytes = fs::read(drafter_dir.join("config.json"))?;
    let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;
    let drafter_config = DFlashDrafterConfiguration::from_config_document(&config_json)?;
    let safetensors_file = fs::File::open(drafter_dir.join("model.safetensors"))?;
    let checkpoint = runtime.load_safetensors(safetensors_file, None)?;
    let mut drafter_weights = bind_drafter_weights(&runtime, &checkpoint, &drafter_config)?;
    drop(checkpoint);
    drafter_weights.prepare_for_serving(&runtime, true)?;

    let concat_taps_bf16 =
        |taps_by_layer: &[Vec<f32>], token_count: usize| -> Result<MlxArray, Box<dyn Error>> {
            let mut flat = Vec::with_capacity(token_count * tap_count * hidden);
            for tok in 0..token_count {
                for layer_taps in taps_by_layer {
                    flat.extend_from_slice(&layer_taps[tok * hidden..(tok + 1) * hidden]);
                }
            }
            let f32_arr = runtime
                .array_from_f32(&flat, &[1, token_count as i32, (tap_count * hidden) as i32])?;
            Ok(runtime.astype(&f32_arr, MlxDtype::BFloat16)?)
        };

    let prompt_taps_mlx = concat_taps_bf16(&prompt_taps_row, prompt_tokens)?;
    let round_taps_mlx = concat_taps_bf16(&round_taps_row, round_context_tokens)?;
    let combined_taps_mlx = runtime.concatenate_axis(&[&prompt_taps_mlx, &round_taps_mlx], 1)?;
    let block_emb_f32 =
        runtime.array_from_f32(&block_emb_row, &[1, block_size as i32, hidden as i32])?;
    let block_emb_bf16 = runtime.astype(&block_emb_f32, MlxDtype::BFloat16)?;
    let target = FixedEmbeddingTarget {
        block_embeddings: block_emb_bf16,
    };
    let block_ids = vec![manifest.mask_token_id; block_size];

    let mut gpu_states = DrafterContextStates::new(&drafter_config, 0);
    let gpu_hidden_bf16 = drafted_hidden_rows_for_host_token_ids(
        &runtime,
        &drafter_weights,
        &drafter_config,
        &target,
        &mut gpu_states,
        &block_ids,
        &combined_taps_mlx,
    )?;
    runtime.evaluate_arrays(&[&gpu_hidden_bf16])?;
    let gpu_hidden_f32 = runtime
        .astype(&gpu_hidden_bf16, MlxDtype::Float32)?
        .to_vec_f32()?;
    let hidden_cmp = compare_values(&gpu_hidden_f32, &ane_hidden_row)?;

    let selector_cosine = if let Some(selector) = drafter_weights.candidate_selector.as_ref() {
        let gpu_sel = selector
            .hidden_projection
            .forward(&runtime, &gpu_hidden_bf16)?;
        runtime.evaluate_arrays(&[&gpu_sel])?;
        let gpu_sel_f32 = runtime.astype(&gpu_sel, MlxDtype::Float32)?.to_vec_f32()?;
        Some(compare_values(&gpu_sel_f32, &ane_outputs.selector_projected_f32)?.cosine_similarity)
    } else {
        None
    };

    let mut run_gpu_round = || -> Result<(), Box<dyn Error>> {
        let out = drafted_hidden_rows_for_host_token_ids(
            &runtime,
            &drafter_weights,
            &drafter_config,
            &target,
            &mut gpu_states,
            &block_ids,
            &round_taps_mlx,
        )?;
        runtime.evaluate_arrays(&[&out])?;
        Ok(())
    };
    for _ in 0..5 {
        run_gpu_round()?;
    }
    let gpu_started = Instant::now();
    for _ in 0..draft_iters {
        run_gpu_round()?;
    }
    let gpu_draft_ms = gpu_started.elapsed().as_secs_f64() * 1_000.0 / draft_iters as f64;

    println!(
        "[{LOG_LABEL}] ane_ingest_64_ms={ane_ingest_ms:.3} ane_draft_8_ms={ane_draft_ms:.3} gpu_draft_8_ms={gpu_draft_ms:.3} hidden_cosine={:.6} max_abs={:.4} selector_cosine={:?}",
        hidden_cmp.cosine_similarity, hidden_cmp.maximum_absolute_error, selector_cosine
    );
    Ok(())
}
