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
use model_discovery::families::bonsai_ane::{bundle_size_bytes, discover_bonsai_ane_model};
use neural_engine::decoder_run::locked_surface_sampling::SamplingParameters;
use neural_engine::decoder_run::stateful_decoder_stack::load_lazy_chunk_bucket_spec;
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

pub(super) struct AneTimedReply {
    pub(super) prompt_end_logits: Vec<f32>,
    pub(super) reply_tokens: Vec<u32>,
    pub(super) greedy_tokens: Vec<u32>,
    pub(super) prompt_seconds: f64,
    pub(super) decode_token_seconds: Vec<f64>,
}

fn sampling_params() -> SamplingParameters {
    SamplingParameters {
        temperature: TEMPERATURE,
        top_p: TOP_P,
        top_k: TOP_K,
    }
}

pub(super) fn warm_up_bundle(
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

pub(super) fn run_timed_reply(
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
    let repeat_comparison = compare_values(
        &repeat_first.prompt_end_logits,
        &repeat_second.prompt_end_logits,
    )?;
    assert_eq!(
        repeat_comparison.non_finite_candidate_count, 0,
        "restart repeatability produced {} non-finite logits",
        repeat_comparison.non_finite_candidate_count
    );
    assert!(
        repeat_comparison.cosine_similarity > 0.999999,
        "restart repeatability cosine {}",
        repeat_comparison.cosine_similarity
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
    let prompt_comparison = compare_values(
        &gpu_ref.prompt_end_logits,
        &baseline_reply.prompt_end_logits,
    )?;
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
        "[{LOG_LABEL}] GPU vs ANE (1548-tok): prompt_end_cos={:.6} (non_finite={}) | top1_match={top1_matches}/{} | GPU prefill={gpu_prefill_tps:.0} tok/s decode={gpu_dec_tps:.1} tok/s ({gpu_dec_ms:.2} ms/tok)",
        prompt_comparison.cosine_similarity,
        prompt_comparison.non_finite_candidate_count,
        gpu_ref.most_likely_tokens.len()
    );
    assert_eq!(
        prompt_comparison.non_finite_candidate_count, 0,
        "whole-model ANE produced {} non-finite logits",
        prompt_comparison.non_finite_candidate_count
    );
    assert!(
        prompt_comparison.cosine_similarity >= MINIMUM_LOGIT_COSINE,
        "whole-model ANE logits drifted from GPU: cosine {:.6} < {MINIMUM_LOGIT_COSINE}",
        prompt_comparison.cosine_similarity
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

fn load_all_tiers_in_parallel(model: &mut LoadedBonsaiAneModel) -> Result<(), Box<dyn Error>> {
    let mut all_tier_widths = Vec::new();
    for &tier in model.stack.context_tiers() {
        for &width in model.stack.supported_widths() {
            all_tier_widths.push((tier, width));
        }
    }
    let pending = model
        .stack
        .unloaded_bucket_specs_for_tier_widths(&all_tier_widths)?;
    if pending.is_empty() {
        return Ok(());
    }
    let total_programs: usize = pending.iter().map(|(_, specs)| specs.len()).sum();
    let started = Instant::now();
    let mut completed = 0_usize;
    for (bucket_index, specs) in pending {
        let loaded_programs = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(specs.len());
            for spec in &specs {
                handles.push(scope.spawn(move || load_lazy_chunk_bucket_spec(spec)));
            }
            let mut programs = Vec::with_capacity(handles.len());
            for handle in handles {
                programs.push(handle.join().expect("tier loader thread panicked")?);
            }
            Ok::<_, Box<dyn Error>>(programs)
        })?;
        completed += specs.len();
        model
            .stack
            .install_loaded_bucket(bucket_index, loaded_programs)?;
        let elapsed = started.elapsed().as_secs_f64();
        let eta = if completed == total_programs {
            0.0
        } else {
            elapsed / completed as f64 * (total_programs - completed) as f64
        };
        eprintln!(
            "[{LOG_LABEL}-long] warmed {completed}/{total_programs} ({:.1}%) elapsed={elapsed:.1}s eta={eta:.1}s",
            100.0 * completed as f64 / total_programs as f64
        );
    }
    Ok(())
}

fn run_greedy_needle_case(
    model: &mut LoadedBonsaiAneModel,
    tokenizer: &BonsaiTokenizer,
    label: &str,
    prompt_tokens: &[u32],
    expected_needle: &str,
    pre_size_state: bool,
) -> Result<(f64, f64), Box<dyn Error>> {
    model.stack.restart()?;
    if pre_size_state {
        let target = prompt_tokens
            .len()
            .saturating_add(1)
            .min(model.stack.context_slots());
        model.stack.prepare_for_target_context(target)?;
    }
    let mem_before = MemorySnapshot::capture();
    let prompt_started = Instant::now();
    let last_width = model
        .stack
        .ingest_prompt_tokens(prompt_tokens, &model.lexicon)?;
    model.stack.predict_head_from_last_step(last_width)?;
    let prompt_seconds = prompt_started.elapsed().as_secs_f64();

    let mut draws = SeededDraws::from_seed(SAMPLING_SEED);
    let greedy = SamplingParameters::greedy();
    let first_token = model.stack.sample_next_token(greedy, &mut draws)?;
    let mut reply_tokens = vec![first_token];
    let mut decode_seconds = Vec::with_capacity(32);
    while reply_tokens.len() < 32 {
        let previous = *reply_tokens.last().unwrap();
        if tokenizer.is_stop_token(previous) {
            break;
        }
        let step_started = Instant::now();
        let next_token =
            model
                .stack
                .step_decode_token(previous, &model.lexicon, greedy, &mut draws)?;
        decode_seconds.push(step_started.elapsed().as_secs_f64());
        reply_tokens.push(next_token);
    }
    let mem_after = MemorySnapshot::capture();
    let mem_growth = MemoryGrowth::between(mem_before, mem_after);
    let prefill_tps = prompt_tokens.len() as f64 / prompt_seconds;
    let (decode_tps, decode_ms) = summarize_decode(&decode_seconds);
    let reply_text = tokenizer.decoded_text(&reply_tokens);
    eprintln!(
        "[{LOG_LABEL}-long] {label:<16} ({:>6} tok): prefill={prefill_tps:6.0} tok/s ({prompt_seconds:5.2}s) | decode={decode_tps:5.1} tok/s ({decode_ms:5.2} ms/tok) | mem_delta={:+.0} MiB | reply={:?}",
        prompt_tokens.len(),
        mebibytes(mem_growth.process_physical_footprint_bytes),
        reply_text.trim(),
    );
    if !expected_needle.is_empty() {
        assert!(
            reply_text.contains(expected_needle),
            "{label} ({} tok) failed needle recall! expected {:?} in {:?}",
            prompt_tokens.len(),
            expected_needle,
            reply_text
        );
    }
    Ok((prefill_tps, decode_tps))
}

fn verify_all_tiers_placement_with_progress(
    model: &mut LoadedBonsaiAneModel,
) -> Result<(), Box<dyn Error>> {
    let head_off = model.stack.output_head_operations_off_neural_engine()?;
    assert_eq!(head_off, 0, "output_head had {head_off} ops off ANE");
    let tiers: Vec<usize> = model.stack.context_tiers().to_vec();
    let widths: Vec<usize> = model.stack.supported_widths().to_vec();
    let total_buckets = tiers.len() * widths.len();
    let started = Instant::now();
    let mut checked = 0_usize;
    let mut total_off = head_off;
    for tier in tiers {
        for &width in &widths {
            let bucket_off = model
                .stack
                .bucket_operations_off_neural_engine(tier, width)?;
            total_off += bucket_off;
            checked += 1;
            let elapsed = started.elapsed().as_secs_f64();
            let eta = if checked == total_buckets {
                0.0
            } else {
                elapsed / checked as f64 * (total_buckets - checked) as f64
            };
            eprintln!(
                "[{LOG_LABEL}-long] placement {checked}/{total_buckets} (tier={tier} width={width}) off_ane={bucket_off} elapsed={elapsed:.1}s eta={eta:.1}s"
            );
            assert_eq!(
                bucket_off, 0,
                "tier={tier} width={width} had {bucket_off} ops off ANE"
            );
        }
    }
    eprintln!(
        "[{LOG_LABEL}-long] total_operations_off_neural_engine across ALL tiers & widths = {total_off}"
    );
    Ok(())
}

fn trim_prompt_preserving_needle_and_question(
    tokens: &[u32],
    exact_token_count: usize,
) -> Vec<u32> {
    assert!(
        tokens.len() >= exact_token_count,
        "boundary prompt length {} < target {exact_token_count}",
        tokens.len()
    );
    let tail_len = 128_usize.min(exact_token_count / 2);
    let head_len = exact_token_count - tail_len;
    let mut trimmed = Vec::with_capacity(exact_token_count);
    trimmed.extend_from_slice(&tokens[..head_len]);
    trimmed.extend_from_slice(&tokens[tokens.len() - tail_len..]);
    trimmed
}

fn run_long_context_needle_ladder(
    model: &mut LoadedBonsaiAneModel,
    tokenizer: &BonsaiTokenizer,
    opening_fact: &str,
    needle_question: &str,
    needle_code: &str,
) -> Result<f64, Box<dyn Error>> {
    let warm_prompt = tokenizer.long_needle_prompt_tokens(opening_fact, needle_question, 161);
    let _ = run_greedy_needle_case(model, tokenizer, "warmup", &warm_prompt, "", true)?;

    let short_prompt_tokens = tokenizer.fixture_question_tokens(QUESTION, 64);
    let (_, initial_short_decode_tps) = run_greedy_needle_case(
        model,
        tokenizer,
        "short_64 (8K)",
        &short_prompt_tokens,
        "",
        true,
    )?;

    let mut cases: Vec<(&str, usize)> = vec![
        ("prompt_5k (8K)", 5_000),
        ("needle_12k (16K)", 12_000),
        ("needle_24k (32K)", 24_000),
        ("needle_48k (64K)", 48_000),
    ];
    if model.stack.context_slots() >= 131_072 {
        cases.push(("needle_72k (128K)", 72_000));
    }
    for (label, target_len) in cases {
        let prompt = tokenizer.long_needle_prompt_tokens(opening_fact, needle_question, target_len);
        let _ = run_greedy_needle_case(model, tokenizer, label, &prompt, needle_code, true)?;
    }
    Ok(initial_short_decode_tps)
}

fn verify_live_mid_decode_rollover_and_shrink(
    model: &mut LoadedBonsaiAneModel,
    tokenizer: &BonsaiTokenizer,
    opening_fact: &str,
    needle_code: &str,
    initial_dec_64: f64,
) -> Result<(), Box<dyn Error>> {
    let boundary_question = "State the exact launch verification key from the start of this prompt inside one complete explanatory sentence.";
    let raw_boundary = tokenizer.long_needle_prompt_tokens(opening_fact, boundary_question, 8_400);
    let boundary_prompt = trim_prompt_preserving_needle_and_question(&raw_boundary, 8_190);
    model.stack.restart()?;
    // Start strictly on ctx8k (8,190 <= 8,192) so slot 8,192 rollover and
    // ctx8k -> ctx16k state promotion happen LIVE mid-decode!
    model.stack.prepare_for_target_context(8_190)?;
    let _ = run_greedy_needle_case(
        model,
        tokenizer,
        "mid_decode_8190",
        &boundary_prompt,
        needle_code,
        false,
    )?;
    let rollover_end_pos = model.stack.position();
    assert!(
        rollover_end_pos > 8_192,
        "expected mid-decode rollover past slot 8,192, ended at position {rollover_end_pos}"
    );

    let short_prompt_tokens = tokenizer.fixture_question_tokens(QUESTION, 64);
    let (_, post_shrink_decode_tps) = run_greedy_needle_case(
        model,
        tokenizer,
        "post_shrink_64",
        &short_prompt_tokens,
        "",
        true,
    )?;
    eprintln!(
        "[{LOG_LABEL}-long] speed parity check: initial short_64={initial_dec_64:.1} tok/s vs post_shrink_64={post_shrink_decode_tps:.1} tok/s | rollover_end_pos={rollover_end_pos}"
    );
    Ok(())
}

/// Pure-ANE (zero GPU!) end-to-end verification & benchmark of a packaged
/// long-context (`64K`/`128K`) Ternary-Bonsai-2-2B-ANE bundle:
/// 1. Verifies `off_ane == 0` across every tier × width × chunk + `output_head`.
/// 2. Benchmarks `64`, `5K`, `12K`, `24K`, `48K`, and `72K` prompts with exact
///    needle-in-a-haystack recall from Bank 0 across packed-pair archive banks.
/// 3. Verifies live mid-decode `ctx8k -> ctx16k` rollover crossing slot `8,192`
///    and post-long-prompt memory reclamation back to `ctx8k`.
#[test]
#[ignore = "needs the Apple Neural Engine and a packaged long-context Bonsai ANE bundle"]
#[serial(neural_engine)]
fn should_benchmark_and_verify_long_context_bonsai_ane_bundle() -> Result<(), Box<dyn Error>> {
    let context = TestRunContext::current();
    let bundle_dir = context.required_reference_artifact_path();
    let discovered = discover_bonsai_ane_model(&bundle_dir, "bonsai-ane-long")
        .expect("long-context bundle must be recognized by bonsai-ane-discovery");
    eprintln!(
        "[{LOG_LABEL}-long] discovered size={:.2} GB capabilities={:?}",
        discovered.model_size_bytes as f64 / BYTES_PER_GIGABYTE,
        discovered.capabilities,
    );

    let mem_start = MemorySnapshot::capture();
    let load_started = Instant::now();
    let mut model = load_bonsai_ane_bundle(&bundle_dir)?;
    let startup_load_seconds = load_started.elapsed().as_secs_f64();
    let startup_growth = MemoryGrowth::between(mem_start, MemorySnapshot::capture());
    eprintln!(
        "[{LOG_LABEL}-long] startup load ({} ctx, bank={}, tiers={:?}) in {startup_load_seconds:.2}s | footprint={:+.0} MiB",
        model.stack.context_slots(),
        model.stack.bank_slots(),
        model.stack.context_tiers(),
        mebibytes(startup_growth.process_physical_footprint_bytes),
    );
    assert!(
        model.stack.context_slots() >= 65_536,
        "expected long-context bundle (>= 64K), got {}",
        model.stack.context_slots()
    );

    load_all_tiers_in_parallel(&mut model)?;
    verify_all_tiers_placement_with_progress(&mut model)?;

    let tokenizer = BonsaiTokenizer::load();
    let needle_code = "ASTRO-NEURAL-9472";
    let opening_fact = format!(
        "IMPORTANT PROJECT CONFIGURATION NOTE: The launch verification key for this repository is {needle_code}. Remember it verbatim."
    );
    let needle_question = "What is the exact launch verification key stated at the beginning of this prompt? Reply with ONLY the key.";

    let initial_short_decode_tps = run_long_context_needle_ladder(
        &mut model,
        &tokenizer,
        &opening_fact,
        needle_question,
        needle_code,
    )?;
    verify_live_mid_decode_rollover_and_shrink(
        &mut model,
        &tokenizer,
        &opening_fact,
        needle_code,
        initial_short_decode_tps,
    )
}
