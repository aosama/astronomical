//! Rung 4 of issue #2900, the two ends of the model: the embedding lookup on
//! the CPU and the output head on the Neural Engine, each against today's GPU
//! engine on the coding fixture's first tokens.
//!
//! The lookup is compared with the GPU's token meanings. The head is given
//! the GPU's own output of the last layer, one token at a time, and its
//! logits over the whole lexicon are compared with the GPU's, with whether
//! both would pick the same most likely token.

use std::error::Error;
use std::time::Instant;

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use neural_engine::decoder_run::token_sampling::most_likely_token;
use neural_engine::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};
use serial_test::serial;

use crate::support::bonsai_gpu_reference::BonsaiGpuReference;
use crate::support::bonsai_layer_journey::{MINIMUM_COSINE_SIMILARITY, token_block};
use crate::support::bonsai_lexicon::BonsaiLexicon;
use crate::support::bonsai_output_head::BonsaiOutputHead;
use crate::support::graph_probe::time_predictions;
use crate::support::ternary_checkpoint::TernaryCheckpoint;

const LOG_LABEL: &str = "bonsai-head";
const TOKEN_COUNT: usize = 64;
/// Every eighth token's logits are compared: eight heads' worth.
const COMPARED_TOKEN_STRIDE: usize = 8;
/// The GPU keeps token meanings in a 16-bit float; the lookup rounds once.
const MAXIMUM_MEANING_ERROR: f64 = 2.0e-3;

#[test]
#[ignore = "needs the Neural Engine, the GPU and --configuration naming Ternary-Bonsai-2-2B as model_directory"]
#[serial(neural_engine)]
fn should_look_up_and_score_bonsai_tokens_as_the_gpu_does() -> Result<(), Box<dyn Error>> {
    let started_at = Instant::now();
    let reference = BonsaiGpuReference::load();
    let tokens = reference.fixture_tokens(TOKEN_COUNT);
    let gpu_token_meanings = reference.residual_streams(&tokens, 0).swap_remove(0);
    let (final_streams, gpu_logits) = reference.final_streams_and_logits(&tokens);
    drop(reference);
    let mut checkpoint = TernaryCheckpoint::open();
    let lexicon = BonsaiLexicon::read(&mut checkpoint);
    let meaning_comparison = compare_values(
        &gpu_token_meanings,
        &f16_bits_slice_to_f32(&lexicon.token_meanings(&tokens)),
    )?;
    eprintln!(
        "[{LOG_LABEL}] embedding lookup on the CPU, {TOKEN_COUNT} tokens: {meaning_comparison}"
    );
    let directory = tempfile::tempdir()?;
    let load_started_at = Instant::now();
    let mut head = BonsaiOutputHead::load(&lexicon, directory.path(), LOG_LABEL)?;
    eprintln!(
        "[{LOG_LABEL}] head encoded and loaded in {:.1} s; {} weights merged by full lookup tables",
        load_started_at.elapsed().as_secs_f64(),
        head.merged_weight_count
    );
    let lexicon_token_count = lexicon.token_count();
    let mut lowest_cosine = f64::INFINITY;
    let mut same_pick_count = 0;
    let mut compared_token_count = 0;
    for token_index in (COMPARED_TOKEN_STRIDE - 1..TOKEN_COUNT).step_by(COMPARED_TOKEN_STRIDE) {
        let final_hidden_states = token_block(&final_streams, TOKEN_COUNT, token_index, 1);
        let logits = head.logits(&f32_slice_to_f16_bits(&final_hidden_states))?;
        let gpu_token_logits =
            &gpu_logits[token_index * lexicon_token_count..][..lexicon_token_count];
        let comparison = compare_values(gpu_token_logits, &logits)?;
        let is_same_pick = most_likely_token(&logits)? == most_likely_token(gpu_token_logits)?;
        eprintln!(
            "[{LOG_LABEL}] logits after token {token_index}: {comparison} | same most likely token: {is_same_pick}"
        );
        lowest_cosine = lowest_cosine.min(comparison.cosine_similarity);
        same_pick_count += usize::from(is_same_pick);
        compared_token_count += 1;
    }
    let timing = time_predictions(&mut head.program)?;
    eprintln!(
        "[{LOG_LABEL}] verdict: lowest logit cosine {lowest_cosine:.6}, same most likely token for {same_pick_count} of {compared_token_count}; head median {:.2} ms a token; {:.1} s in all",
        timing.median.as_secs_f64() * 1000.0,
        started_at.elapsed().as_secs_f64()
    );
    assert!(meaning_comparison.maximum_absolute_error <= MAXIMUM_MEANING_ERROR);
    assert!(lowest_cosine >= MINIMUM_COSINE_SIMILARITY);
    Ok(())
}
