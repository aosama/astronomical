//! Whole-model benchmark and GPU accuracy verification for a pre-compiled
//! pure-ANE Ternary-Bonsai-2-2B bundle (`cargo xtask package-bonsai-ane`).
//!
//! Pass `--configuration` with `model_directory` naming the source Prism
//! Ternary-Bonsai-2-2B checkpoint (for the GPU reference) and
//! `reference_artifact_path` naming the packaged pure-ANE bundle directory.

use std::error::Error;
use std::time::Instant;

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use astronomical_neural_engine_research::process_memory::{
    MemoryGrowth, MemorySnapshot, mebibytes,
};
use bonsai_ane::{LoadedBonsaiAneModel, load_bonsai_ane_bundle};
use bonsai_ane_discovery::{bundle_size_bytes, discover_bonsai_ane_model};
use neural_engine::decoder_run::locked_surface_sampling::SamplingParameters;
use neural_engine::decoder_run::token_sampling::{SeededDraws, most_likely_token};
use serial_test::serial;
use test_harness::test_run::TestRunContext;

use crate::support::bonsai_gpu_reference::BonsaiGpuReference;
use crate::support::bonsai_tokenizer::BonsaiTokenizer;

const LOG_LABEL: &str = "bonsai-ane-bundle";
const QUESTION: &str = "Using the code above, write a Python function total_weight_kilograms(parcels) that returns the sum of the weights of a list of Parcel objects. Reply with the code only.";
const BASELINE_PROMPT_TOKENS: usize = 3 * 512;
const LONG_PROMPT_TOKENS: usize = 5_000;
const SHORT_PROMPT_TOKENS: usize = 64;
const REPLY_TOKEN_BUDGET: usize = 64;
const TEMPERATURE: f32 = 0.7;
const TOP_P: f32 = 0.95;
const TOP_K: usize = 20;
const SAMPLING_SEED: u64 = 2900;
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
const MINIMUM_LOGIT_COSINE: f64 = 0.999;

struct AneTimedReply {
    prompt_end_logits: Vec<f32>,
    reply_tokens: Vec<u32>,
    greedy_tokens: Vec<u32>,
    prompt_seconds: f64,
    decode_token_seconds: Vec<f64>,
}

fn sampling_params() -> SamplingParameters {
    SamplingParameters {
        temperature: TEMPERATURE,
        top_p: TOP_P,
        top_k: TOP_K,
    }
}

fn warm_up_bundle(
    model: &mut LoadedBonsaiAneModel,
    prompt_tokens: &[u32],
) -> Result<(), Box<dyn Error>> {
    model.stack.restart()?;
    // Warm every declared width bucket (e.g. 128 + 32 + 1 = 161 tokens) so
    // timed prompt measurements reflect steady-state latency rather than one-time
    // lazy Core ML function loads.
    let warm_len = prompt_tokens.len().min(161);
    let last_width = model
        .stack
        .ingest_prompt_tokens(&prompt_tokens[..warm_len], &model.lexicon)?;
    model.stack.predict_head_from_last_step(last_width)?;
    let mut draws = SeededDraws::from_seed(1);
    let first = model
        .stack
        .sample_next_token(sampling_params(), &mut draws)?;
    let _ = model
        .stack
        .step_decode_token(first, &model.lexicon, sampling_params(), &mut draws)?;
    model.stack.restart()?;
    Ok(())
}

fn step_timed_reply_token(
    model: &mut LoadedBonsaiAneModel,
    previous_token: u32,
    sampling: SamplingParameters,
    draws: &mut SeededDraws,
    capture_logits: bool,
    greedy_tokens: &mut Vec<u32>,
) -> Result<(u32, f64), Box<dyn Error>> {
    let step_started = Instant::now();
    if capture_logits {
        model
            .stack
            .step_decode_without_sampling(previous_token, &model.lexicon)?;
        let step_token = model.stack.sample_next_token(sampling, draws)?;
        let elapsed = step_started.elapsed().as_secs_f64();
        let step_logits = model.stack.read_output_head_logits()?;
        greedy_tokens.push(most_likely_token(&step_logits)?);
        Ok((step_token, elapsed))
    } else {
        let step_token =
            model
                .stack
                .step_decode_token(previous_token, &model.lexicon, sampling, draws)?;
        Ok((step_token, step_started.elapsed().as_secs_f64()))
    }
}

fn run_timed_reply(
    model: &mut LoadedBonsaiAneModel,
    tokenizer: &BonsaiTokenizer,
    prompt_tokens: &[u32],
    capture_logits: bool,
) -> Result<AneTimedReply, Box<dyn Error>> {
    model.stack.restart()?;
    let mut draws = SeededDraws::from_seed(SAMPLING_SEED);
    let sampling = sampling_params();

    let prompt_started = Instant::now();
    let last_width = model
        .stack
        .ingest_prompt_tokens(prompt_tokens, &model.lexicon)?;
    model.stack.predict_head_from_last_step(last_width)?;
    let prompt_seconds = prompt_started.elapsed().as_secs_f64();

    let mut prompt_end_logits = Vec::new();
    let mut greedy_tokens = Vec::new();
    if capture_logits {
        prompt_end_logits = model.stack.read_output_head_logits()?;
        greedy_tokens.push(most_likely_token(&prompt_end_logits)?);
    }
    let first_token = model.stack.sample_next_token(sampling, &mut draws)?;
    let mut reply_tokens = vec![first_token];
    let mut decode_token_seconds = Vec::with_capacity(REPLY_TOKEN_BUDGET);

    while reply_tokens.len() < REPLY_TOKEN_BUDGET {
        let previous = *reply_tokens.last().unwrap();
        if tokenizer.is_stop_token(previous) {
            break;
        }
        let (next_token, elapsed) = step_timed_reply_token(
            model,
            previous,
            sampling,
            &mut draws,
            capture_logits,
            &mut greedy_tokens,
        )?;
        decode_token_seconds.push(elapsed);
        reply_tokens.push(next_token);
    }

    Ok(AneTimedReply {
        prompt_end_logits,
        reply_tokens,
        greedy_tokens,
        prompt_seconds,
        decode_token_seconds,
    })
}

fn summarize_decode(seconds: &[f64]) -> (f64, f64) {
    if seconds.is_empty() {
        return (0.0, 0.0);
    }
    let total: f64 = seconds.iter().sum();
    let mean_ms = (total / seconds.len() as f64) * 1.0e3;
    let tok_per_sec = seconds.len() as f64 / total;
    (tok_per_sec, mean_ms)
}

fn verify_restart_repeatability(
    model: &mut LoadedBonsaiAneModel,
    tokenizer: &BonsaiTokenizer,
    prompt_prefix: &[u32],
) -> Result<(), Box<dyn Error>> {
    model.stack.restart()?;
    let repeat_first = run_timed_reply(model, tokenizer, prompt_prefix, true)?;
    let repeat_second = run_timed_reply(model, tokenizer, prompt_prefix, true)?;
    assert_eq!(
        repeat_first.greedy_tokens[0], repeat_second.greedy_tokens[0],
        "restart() must produce identical first greedy token"
    );
    let repeat_cos = compare_values(
        &repeat_first.prompt_end_logits,
        &repeat_second.prompt_end_logits,
    )?
    .cosine_similarity;
    assert!(
        repeat_cos > 0.999999,
        "restart repeatability cosine {repeat_cos}"
    );
    Ok(())
}

fn verify_against_gpu_reference(
    baseline_prompt: &[u32],
    baseline_reply: &AneTimedReply,
) -> Result<(), Box<dyn Error>> {
    let gpu = BonsaiGpuReference::load();
    let read_reply_tokens =
        &baseline_reply.reply_tokens[..baseline_reply.decode_token_seconds.len()];
    let gpu_ref = gpu.reply_reference(baseline_prompt, read_reply_tokens);
    let prompt_cos = compare_values(
        &gpu_ref.prompt_end_logits,
        &baseline_reply.prompt_end_logits,
    )?
    .cosine_similarity;
    let mut top1_matches = 0_usize;
    for (ane_tok, gpu_tok) in baseline_reply
        .greedy_tokens
        .iter()
        .zip(&gpu_ref.most_likely_tokens)
    {
        if ane_tok == gpu_tok {
            top1_matches += 1;
        }
    }
    let gpu_prefill_tps = baseline_prompt.len() as f64 / gpu_ref.prompt_seconds;
    let (gpu_dec_tps, gpu_dec_ms) = summarize_decode(&gpu_ref.reply_token_seconds);
    eprintln!(
        "[{LOG_LABEL}] GPU vs ANE (1548-tok): prompt_end_cos={prompt_cos:.6} | top1_match={top1_matches}/{} | GPU prefill={gpu_prefill_tps:.0} tok/s decode={gpu_dec_tps:.1} tok/s ({gpu_dec_ms:.2} ms/tok)",
        gpu_ref.most_likely_tokens.len()
    );
    assert!(
        prompt_cos >= MINIMUM_LOGIT_COSINE,
        "whole-model ANE logits drifted from GPU: cosine {prompt_cos:.6} < {MINIMUM_LOGIT_COSINE}"
    );
    Ok(())
}

#[test]
#[ignore = "needs the Neural Engine, source Bonsai checkpoint, and packaged pure-ANE bundle"]
#[serial(neural_engine)]
fn should_benchmark_packaged_bonsai_ane_bundle_against_gpu() -> Result<(), Box<dyn Error>> {
    let context = TestRunContext::current();
    let bundle_dir = context.required_reference_artifact_path();
    let discovered = discover_bonsai_ane_model(&bundle_dir, "bonsai-ane-bench")
        .expect("packaged bundle must be recognized by bonsai-ane-discovery");
    eprintln!(
        "[{LOG_LABEL}] discovered family={} size={:.2} GB",
        discovered.model_family.as_str(),
        discovered.model_size_bytes as f64 / BYTES_PER_GIGABYTE
    );

    let mem_before = MemorySnapshot::capture();
    let load_started = Instant::now();
    let mut model = load_bonsai_ane_bundle(&bundle_dir)?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    let mem_after = MemorySnapshot::capture();
    let load_growth = MemoryGrowth::between(mem_before, mem_after);
    let bundle_gb = bundle_size_bytes(&bundle_dir, &model.manifest) as f64 / BYTES_PER_GIGABYTE;
    eprintln!(
        "[{LOG_LABEL}] loaded bundle ({bundle_gb:.2} GB, ctx={}, widths={:?}) in {load_seconds:.2}s | footprint={:+.0} MiB wired={:+.0} MiB",
        model.stack.context_slots(),
        model.stack.supported_widths(),
        mebibytes(load_growth.process_physical_footprint_bytes),
        mebibytes(load_growth.system_wired_bytes),
    );

    let tokenizer = BonsaiTokenizer::load();
    let baseline_prompt = tokenizer.fixture_question_tokens(QUESTION, BASELINE_PROMPT_TOKENS);
    let warm_started = Instant::now();
    warm_up_bundle(&mut model, &baseline_prompt)?;
    eprintln!(
        "[{LOG_LABEL}] warmup (incl. lazy prompt bucket load) took {:.2}s",
        warm_started.elapsed().as_secs_f64()
    );

    let baseline_reply = run_timed_reply(&mut model, &tokenizer, &baseline_prompt, true)?;
    let (base_dec_tps, base_dec_ms) = summarize_decode(&baseline_reply.decode_token_seconds);
    let base_prefill_tps = baseline_prompt.len() as f64 / baseline_reply.prompt_seconds;
    eprintln!(
        "[{LOG_LABEL}] 1548-tok coding prompt ({} tokens): prefill={:.0} tok/s ({:.3}s) | decode={:.1} tok/s ({:.2} ms/tok over {} tokens)",
        baseline_prompt.len(),
        base_prefill_tps,
        baseline_reply.prompt_seconds,
        base_dec_tps,
        base_dec_ms,
        baseline_reply.decode_token_seconds.len(),
    );
    eprintln!(
        "[{LOG_LABEL}] reply (temp {TEMPERATURE}):\n{}",
        tokenizer.decoded_text(&baseline_reply.reply_tokens)
    );

    verify_restart_repeatability(&mut model, &tokenizer, &baseline_prompt[..128])?;

    let long_prompt = tokenizer.fixture_question_tokens(QUESTION, LONG_PROMPT_TOKENS);
    let long_reply = run_timed_reply(&mut model, &tokenizer, &long_prompt, false)?;
    let (long_dec_tps, long_dec_ms) = summarize_decode(&long_reply.decode_token_seconds);
    eprintln!(
        "[{LOG_LABEL}] 5000-tok long coding prompt ({} tokens): prefill={:.0} tok/s ({:.3}s) | decode={:.1} tok/s ({:.2} ms/tok over {} tokens)",
        long_prompt.len(),
        long_prompt.len() as f64 / long_reply.prompt_seconds,
        long_reply.prompt_seconds,
        long_dec_tps,
        long_dec_ms,
        long_reply.decode_token_seconds.len(),
    );

    let short_prompt = tokenizer.fixture_question_tokens(QUESTION, SHORT_PROMPT_TOKENS);
    let short_reply = run_timed_reply(&mut model, &tokenizer, &short_prompt, false)?;
    let (short_dec_tps, short_dec_ms) = summarize_decode(&short_reply.decode_token_seconds);
    eprintln!(
        "[{LOG_LABEL}] short coding prompt ({} tokens): TTFT={:.1} ms ({:.0} tok/s) | decode={:.1} tok/s ({:.2} ms/tok)",
        short_prompt.len(),
        short_reply.prompt_seconds * 1.0e3,
        short_prompt.len() as f64 / short_reply.prompt_seconds,
        short_dec_tps,
        short_dec_ms,
    );

    drop(model);
    verify_against_gpu_reference(&baseline_prompt, &baseline_reply)
}
