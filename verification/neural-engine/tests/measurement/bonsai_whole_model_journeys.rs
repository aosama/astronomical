//! Rung 4 of issue #2900: all of Ternary-Bonsai-2-2B on the Neural Engine.
//! It reads a chat prompt cut from the coding fixture and writes a reply at
//! temperature 0.7, with the CPU doing only the tokenizer, the embedding
//! lookup, the sampling and the moving of data between the 49 programs.
//!
//! No GPU model exists in the process until the reply is written. Today's
//! GPU engine is loaded afterwards and handed the same prompt and reply, for
//! its speed, its logits and its layer outputs to compare with.

use std::error::Error;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use astronomical_neural_engine_research::process_memory::{
    MemoryGrowth, MemorySnapshot, mebibytes,
};
use neural_engine::decoder_run::token_sampling::{SeededDraws, most_likely_token, sampled_token};
use serial_test::serial;

use crate::support::bonsai_gpu_reference::{BonsaiGpuReference, GpuReplyReference};
use crate::support::bonsai_layer_programs::{
    CONTEXT_SLOT_COUNT, LAYER_COUNT, PROMPT_BLOCK_TOKEN_COUNT,
};
use crate::support::bonsai_tokenizer::BonsaiTokenizer;
use crate::support::bonsai_whole_model::BonsaiWholeModel;
use crate::support::directory_size::directory_size_bytes;

const LOG_LABEL: &str = "bonsai-whole";
const QUESTION: &str = "Using the code above, write a Python function total_weight_kilograms(parcels) that returns the sum of the weights of a list of Parcel objects. Reply with the code only.";
/// Three prompt blocks, so the prompt programs read nearly all of it.
const MINIMUM_PROMPT_TOKEN_COUNT: usize = 3 * PROMPT_BLOCK_TOKEN_COUNT;
const MAXIMUM_REPLY_TOKEN_COUNT: usize = 96;
const TEMPERATURE: f32 = 0.7;
const SAMPLING_SEED: u64 = 2900;
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
/// One DeltaNet layer and one attention layer, reloaded for the warm load.
const RELOADED_LAYER_INDICES: [usize; 2] = [0, 3];
/// Long enough for a power meter beside the run to settle on a reading.
const SUSTAINED_REPLY_DURATION: Duration = Duration::from_secs(8);
/// The end-to-end bar of the goal, on the logits after the prompt.
const MINIMUM_LOGIT_COSINE: f64 = 0.999;

/// What the Neural Engine run produced.
struct NeuralEngineReply {
    prompt_end_logits: Vec<f32>,
    /// The sampled tokens, in order.
    reply_tokens: Vec<u32>,
    /// The most likely token after the prompt, then after each reply token
    /// that was read.
    most_likely_tokens: Vec<u32>,
    prompt_seconds: f64,
    /// Each reply token's lookup, 24 layer predictions, head, logits read
    /// back and sampling: everything between one token and the next.
    reply_token_seconds: Vec<f64>,
    /// The part of each of those the GPU's forward corresponds to: the
    /// lookup, the 24 layer predictions, the head and reading its logits
    /// back, with no sampling.
    reply_read_seconds: Vec<f64>,
}

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_read_a_prompt_and_write_a_reply_on_the_neural_engine() -> Result<(), Box<dyn Error>> {
    let tokenizer = BonsaiTokenizer::load();
    let prompt_tokens = tokenizer.fixture_question_tokens(QUESTION, MINIMUM_PROMPT_TOKEN_COUNT);
    let directory = tempfile::tempdir()?;
    let memory_before_loading = MemorySnapshot::capture();
    let mut whole_model = BonsaiWholeModel::load(directory.path(), LOG_LABEL)?;
    let memory_after_loading = MemorySnapshot::capture();
    print_load(
        &whole_model,
        MemoryGrowth::between(memory_before_loading, memory_after_loading),
        directory_size_bytes(directory.path())?,
    );
    warm_up(&mut whole_model, &prompt_tokens)?;
    let reply = written_reply(&mut whole_model, &tokenizer, &prompt_tokens)?;
    let memory_after_reply = MemorySnapshot::capture();
    let growth_after_reply = MemoryGrowth::between(memory_before_loading, memory_after_reply);
    eprintln!(
        "[{LOG_LABEL}] memory after the reply, against before loading: process footprint {:+.0} MiB, system wired {:+.0} MiB",
        mebibytes(growth_after_reply.process_physical_footprint_bytes),
        mebibytes(growth_after_reply.system_wired_bytes),
    );
    eprintln!(
        "[{LOG_LABEL}] reply at temperature {TEMPERATURE}, {} tokens:\n{}",
        reply.reply_tokens.len(),
        tokenizer.decoded_text(&reply.reply_tokens)
    );
    whole_model
        .stack
        .restart(BonsaiWholeModel::empty_states())?;
    let first_block = &prompt_tokens[..PROMPT_BLOCK_TOKEN_COUNT];
    let layer_outputs = whole_model.layer_outputs_for_block(first_block)?;
    sustain_replies(&mut whole_model, &reply.reply_tokens)?;
    let reload_summary =
        BonsaiWholeModel::reload_summary(directory.path(), LOG_LABEL, &RELOADED_LAYER_INDICES)?;
    eprintln!(
        "[{LOG_LABEL}] warm load, {} programs written and loaded a second time: {:.1} s of wall time with encoding their weights; Core ML compile {:.2} s and load {:.2} s summed",
        reload_summary.program_count,
        reload_summary.wall_seconds,
        reload_summary.compile_seconds,
        reload_summary.model_load_seconds,
    );

    let reference = BonsaiGpuReference::load();
    let read_reply_tokens = &reply.reply_tokens[..reply.reply_token_seconds.len()];
    let gpu_reply = reference.reply_reference(&prompt_tokens, read_reply_tokens);
    let gpu_layer_outputs = reference.residual_streams(first_block, LAYER_COUNT - 1);
    drop(reference);
    print_layer_drift(&gpu_layer_outputs, &layer_outputs)?;
    print_speed(&prompt_tokens, &reply, &gpu_reply);
    let logit_cosine = print_agreement(&reply, &gpu_reply)?;
    assert!(
        logit_cosine >= MINIMUM_LOGIT_COSINE,
        "the logits after the prompt have cosine {logit_cosine:.6} with the GPU's"
    );
    Ok(())
}

fn print_load(whole_model: &BonsaiWholeModel, memory_growth: MemoryGrowth, package_bytes: u64) {
    let load_summary = whole_model.load_summary;
    eprintln!(
        "[{LOG_LABEL}] {} programs written, compiled and loaded in {:.1} s of wall time; Core ML compile {:.1} s and load {:.1} s summed over programs; {} operations off the Neural Engine; {} weights merged by full lookup tables",
        load_summary.program_count,
        load_summary.wall_seconds,
        load_summary.compile_seconds,
        load_summary.model_load_seconds,
        load_summary.operations_off_the_neural_engine,
        load_summary.merged_weight_count,
    );
    eprintln!(
        "[{LOG_LABEL}] packages on disk {:.2} GB; after loading: process footprint {:+.0} MiB, system wired {:+.0} MiB",
        package_bytes as f64 / BYTES_PER_GIGABYTE,
        mebibytes(memory_growth.process_physical_footprint_bytes),
        mebibytes(memory_growth.system_wired_bytes),
    );
}

/// One prompt block and one reply token through every program, so the timed
/// run starts warm; the states are emptied again afterwards.
fn warm_up(
    whole_model: &mut BonsaiWholeModel,
    prompt_tokens: &[u32],
) -> Result<(), Box<dyn Error>> {
    let started_at = Instant::now();
    whole_model.read_prompt(&prompt_tokens[..PROMPT_BLOCK_TOKEN_COUNT])?;
    whole_model.read_reply_token(prompt_tokens[PROMPT_BLOCK_TOKEN_COUNT])?;
    whole_model
        .stack
        .restart(BonsaiWholeModel::empty_states())?;
    eprintln!(
        "[{LOG_LABEL}] warm-up, one block and one token: {:.2} s",
        started_at.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Seconds since 1970, so a meter running beside the journey can find a phase.
fn wall_clock_seconds() -> f64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(since_epoch) => since_epoch.as_secs_f64(),
        Err(_) => 0.0,
    }
}

/// Reads `reply_tokens` over and over for `SUSTAINED_REPLY_DURATION`, the
/// steady reply load a power reading needs, on top of the one prompt block
/// the layers hold. Nothing is sampled, so it is the read and the head alone,
/// and it stops early if the context slots fill.
fn sustain_replies(
    whole_model: &mut BonsaiWholeModel,
    reply_tokens: &[u32],
) -> Result<(), Box<dyn Error>> {
    let started_at_wall_clock = wall_clock_seconds();
    let started_at = Instant::now();
    let mut read_token_count = 0_usize;
    let free_slot_count = CONTEXT_SLOT_COUNT - PROMPT_BLOCK_TOKEN_COUNT;
    while started_at.elapsed() < SUSTAINED_REPLY_DURATION && read_token_count < free_slot_count {
        whole_model.read_reply_token(reply_tokens[read_token_count % reply_tokens.len()])?;
        read_token_count += 1;
    }
    eprintln!(
        "[{LOG_LABEL}] sustained reply load: {read_token_count} tokens in {:.1} s, {:.1} tokens a second, wall clock {started_at_wall_clock:.1} to {:.1}",
        started_at.elapsed().as_secs_f64(),
        read_token_count as f64 / started_at.elapsed().as_secs_f64(),
        wall_clock_seconds(),
    );
    Ok(())
}

/// Reads the prompt, then samples and reads reply tokens until a stop token
/// or the reply limit.
fn written_reply(
    whole_model: &mut BonsaiWholeModel,
    tokenizer: &BonsaiTokenizer,
    prompt_tokens: &[u32],
) -> Result<NeuralEngineReply, Box<dyn Error>> {
    let mut draws = SeededDraws::from_seed(SAMPLING_SEED);
    let prompt_started_at = Instant::now();
    let prompt_end_logits = whole_model.read_prompt(prompt_tokens)?;
    let prompt_seconds = prompt_started_at.elapsed().as_secs_f64();
    let mut reply = NeuralEngineReply {
        most_likely_tokens: vec![most_likely_token(&prompt_end_logits)?],
        prompt_end_logits,
        reply_tokens: Vec::new(),
        prompt_seconds,
        reply_token_seconds: Vec::new(),
        reply_read_seconds: Vec::new(),
    };
    let mut token_started_at = Instant::now();
    let mut reply_token = sampled_token(&reply.prompt_end_logits, TEMPERATURE, &mut draws)?;
    loop {
        if tokenizer.is_stop_token(reply_token) {
            return Ok(reply);
        }
        reply.reply_tokens.push(reply_token);
        if reply.reply_tokens.len() == MAXIMUM_REPLY_TOKEN_COUNT {
            return Ok(reply);
        }
        let read_started_at = Instant::now();
        let logits = whole_model.read_reply_token(reply_token)?;
        reply
            .reply_read_seconds
            .push(read_started_at.elapsed().as_secs_f64());
        reply.most_likely_tokens.push(most_likely_token(&logits)?);
        reply_token = sampled_token(&logits, TEMPERATURE, &mut draws)?;
        reply
            .reply_token_seconds
            .push(token_started_at.elapsed().as_secs_f64());
        token_started_at = Instant::now();
    }
}

/// Each layer's output for the first prompt block, the stack running on its
/// own outputs, against the GPU's stack doing the same.
fn print_layer_drift(
    gpu_residual_streams: &[Vec<f32>],
    layer_outputs: &[Vec<f32>],
) -> Result<(), Box<dyn Error>> {
    for (layer_index, layer_output) in layer_outputs.iter().enumerate() {
        let comparison = compare_values(&gpu_residual_streams[layer_index + 1], layer_output)?;
        eprintln!(
            "[{LOG_LABEL}] chained layer {layer_index:>2}, first block: cosine {:.6}, largest error over rms {:.4}, non-finite {}",
            comparison.cosine_similarity,
            comparison.maximum_error_relative_to_reference_rms,
            comparison.non_finite_candidate_count,
        );
    }
    Ok(())
}

fn print_speed(prompt_tokens: &[u32], reply: &NeuralEngineReply, gpu_reply: &GpuReplyReference) {
    let prompt_token_count = prompt_tokens.len() as f64;
    eprintln!(
        "[{LOG_LABEL}] prompt of {} tokens: Neural Engine {:.2} s, {:.0} tokens a second; GPU {:.2} s, {:.0} tokens a second",
        prompt_tokens.len(),
        reply.prompt_seconds,
        prompt_token_count / reply.prompt_seconds,
        gpu_reply.prompt_seconds,
        prompt_token_count / gpu_reply.prompt_seconds,
    );
    let neural_engine_median = median_seconds(&reply.reply_token_seconds);
    let neural_engine_read_median = median_seconds(&reply.reply_read_seconds);
    let gpu_median = median_seconds(&gpu_reply.reply_token_seconds);
    eprintln!(
        "[{LOG_LABEL}] reply, {} tokens read, token to token with sampling: Neural Engine median {:.1} ms, {:.1} tokens a second",
        reply.reply_token_seconds.len(),
        neural_engine_median * 1.0e3,
        1.0 / neural_engine_median,
    );
    eprintln!(
        "[{LOG_LABEL}] reply, the read alone, like for like: Neural Engine median {:.1} ms, {:.1} tokens a second; GPU forward median {:.1} ms, {:.1} tokens a second",
        neural_engine_read_median * 1.0e3,
        1.0 / neural_engine_read_median,
        gpu_median * 1.0e3,
        1.0 / gpu_median,
    );
}

/// How closely the two engines agree, and the cosine of the logits after the
/// prompt.
fn print_agreement(
    reply: &NeuralEngineReply,
    gpu_reply: &GpuReplyReference,
) -> Result<f64, Box<dyn Error>> {
    let comparison = compare_values(&gpu_reply.prompt_end_logits, &reply.prompt_end_logits)?;
    eprintln!("[{LOG_LABEL}] logits after the prompt against the GPU's: {comparison}");
    let mut same_token_count = 0;
    for (neural_engine_token, gpu_token) in reply
        .most_likely_tokens
        .iter()
        .zip(&gpu_reply.most_likely_tokens)
    {
        if neural_engine_token == gpu_token {
            same_token_count += 1;
        }
    }
    eprintln!(
        "[{LOG_LABEL}] same most likely token as the GPU at {same_token_count} of {} positions",
        reply.most_likely_tokens.len()
    );
    Ok(comparison.cosine_similarity)
}

/// The middle value; zero for no samples, which a one-token reply has.
fn median_seconds(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted_samples = samples.to_vec();
    sorted_samples.sort_by(f64::total_cmp);
    sorted_samples[sorted_samples.len() / 2]
}
