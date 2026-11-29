//! Inkling 2 Mini's forward against the pinned reference (issue #2772).
//!
//! The fixtures are written by `generate_inkling2_loop_reference.py` from
//! mlx-lm pull request 2086 with its fused kernels off, which is the path
//! this forward follows step for step. Three contracts:
//!
//! - every one of the 48 visits reproduces the reference's rows on a short
//!   prompt;
//! - a prompt read in parts, down to one token at a time, agrees with the
//!   same prompt read whole;
//! - a prompt longer than the sliding window, read in chunks, is followed
//!   by the reference's greedy reply.
//!
//! Two correct forwards that round differently do not agree to the bit: 48
//! visits of bfloat16 arithmetic with top-8 expert routing turn one
//! rounding step into a different expert now and then. Where the paths are
//! the same the bound is tight; where MLX picks other kernels (a single
//! token, a fused attention) the bound is the measured rounding spread.

use std::fs::File;
use std::time::Duration;

use inkling2::{ForwardObservations, VisitEvaluation};
use mlx_bridge::{MlxArray, MlxDtype};
use model_serving::{PerformanceAttribution, RequestDecoderStateStack};
use serial_test::file_serial;
use tokio::time::timeout;

use super::inkling2_loading::{LoadedInkling2, load_inkling2};

const REFERENCE_FIXTURE_JSON: &str = include_str!("../../fixtures/inkling2_loop_reference.json");
const REFERENCE_ROWS_FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/inkling2_loop_reference_rows.safetensors"
);
const JOURNEY_BUDGET: Duration = Duration::from_secs(180);

struct RowDistance {
    worst_gap: f32,
    mean_gap: f32,
    cosine: f64,
}

impl RowDistance {
    /// The same arithmetic in the same order: only the last bfloat16 step
    /// of a few channels may differ.
    fn is_same_path(&self) -> bool {
        self.cosine >= 0.99999 && self.mean_gap <= 0.005
    }

    /// The spread between two correct forwards that round differently.
    ///
    /// Measured on the short prompt (2026-11-28): token by token against
    /// whole gave cosine 0.9986 to 0.9990 and a mean gap up to 0.10; the
    /// reference with its fused kernels on against itself with them off
    /// gave cosine 0.9989 to 0.9998, a mean gap up to 0.10 and a worst
    /// channel of 3.5. A suffix read without its prefix gives cosine 0.57,
    /// so a structural mistake is far outside.
    fn is_within_rounding_spread(&self) -> bool {
        self.cosine >= 0.998 && self.mean_gap <= 0.13
    }

    fn summary(&self) -> String {
        format!(
            "worst {:.4} mean {:.5} cosine {:.7}",
            self.worst_gap, self.mean_gap, self.cosine
        )
    }
}

fn reference_fixture() -> serde_json::Value {
    serde_json::from_str(REFERENCE_FIXTURE_JSON).expect("the reference fixture is JSON")
}

#[tokio::test]
#[ignore = "loads Inkling 2 Mini and runs the 48-visit forward"]
#[file_serial]
async fn should_reproduce_the_reference_rows_at_every_visit() {
    timeout(JOURNEY_BUDGET, assert_every_visit_matches_the_reference())
        .await
        .expect("the Inkling 2 visit journey must finish within its budget");
}

async fn assert_every_visit_matches_the_reference() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let loaded = load_inkling2();
    let short_prompt = &reference_fixture()["short_prompt"];
    let token_ids = integers(&short_prompt["token_ids"]);
    let hidden_size = loaded.model.configuration().hidden_size as usize;
    let reference_rows = reference_last_token_rows(&loaded);
    let mut observations = ForwardObservations {
        visit_inputs: Some(Vec::new()),
    };
    let mut decoder_state = empty_decoder_state(&loaded);
    let final_rows = forward_tokens(&loaded, &token_ids, &mut decoder_state, &mut observations);
    let mut captured_rows = observations
        .visit_inputs
        .expect("visit inputs were requested");
    captured_rows.push(final_rows.retain().expect("the final rows retain"));
    assert_eq!(
        captured_rows.len() * hidden_size,
        reference_rows.len(),
        "the reference holds one row per visit and the final row"
    );
    let mut visits_off_the_path = Vec::new();
    for (row_index, rows) in captured_rows.iter().enumerate() {
        let all_token_rows = float32_values(&loaded, rows);
        let last_token_row = &all_token_rows[all_token_rows.len() - hidden_size..];
        let reference_row = &reference_rows[row_index * hidden_size..(row_index + 1) * hidden_size];
        let distance = row_distance(last_token_row, reference_row);
        eprintln!("[inkling2-visits] row {row_index}: {}", distance.summary());
        if !distance.is_same_path() {
            visits_off_the_path.push(row_index);
        }
    }
    assert!(
        visits_off_the_path.is_empty(),
        "rows entering visits {visits_off_the_path:?} leave the reference's path"
    );
    assert_eq!(
        greedy_tokens(&loaded, &final_rows),
        integers(&short_prompt["greedy_token_ids"]),
        "the forward must choose the reference's greedy tokens"
    );
}

#[tokio::test]
#[ignore = "loads Inkling 2 Mini and reads one prompt whole, in parts and token by token"]
#[file_serial]
async fn should_match_one_forward_when_the_prompt_is_read_in_parts() {
    timeout(JOURNEY_BUDGET, assert_parts_match_one_forward())
        .await
        .expect("the Inkling 2 parts journey must finish within its budget");
}

async fn assert_parts_match_one_forward() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let loaded = load_inkling2();
    let token_ids = integers(&reference_fixture()["short_prompt"]["token_ids"]);
    let token_count = token_ids.len();
    let whole_rows = forward_in_parts(&loaded, &token_ids, &[token_count]);
    let whole_greedy = greedy_tokens_of_values(&loaded, &whole_rows);
    let splits: [(&str, Vec<usize>); 5] = [
        ("one-token prefix", vec![1, token_count - 1]),
        ("one-token suffix", vec![token_count - 1, 1]),
        ("two-token prefix", vec![2, token_count - 2]),
        ("middle", vec![5, token_count - 5]),
        ("token by token", vec![1; token_count]),
    ];
    for (split_name, part_lengths) in splits {
        let part_rows = forward_in_parts(&loaded, &token_ids, &part_lengths);
        let distance = row_distance(&part_rows, &whole_rows);
        eprintln!("[inkling2-parts] {split_name}: {}", distance.summary());
        assert_eq!(
            greedy_tokens_of_values(&loaded, &part_rows),
            whole_greedy,
            "{split_name}: reading in parts must choose the same greedy tokens"
        );
        assert!(
            distance.is_within_rounding_spread(),
            "{split_name}: the rows must stay inside the rounding spread"
        );
    }
    assert_a_missing_prefix_is_noticed(&loaded, &token_ids, &whole_rows);
    assert_a_deferred_forward_matches(&loaded, &token_ids, &whole_rows);
}

/// A forward that leaves evaluation to its caller builds one graph over all
/// 48 visits. Evaluated together with the decoder state, it must give the
/// rows the visit-by-visit forward gave.
fn assert_a_deferred_forward_matches(
    loaded: &LoadedInkling2,
    token_ids: &[i32],
    whole_rows: &[f32],
) {
    let mut decoder_state = empty_decoder_state(loaded);
    let embeddings = loaded
        .model
        .embed_tokens(&loaded.runtime, token_ids)
        .expect("the tokens embed");
    let final_rows = loaded
        .model
        .forward_chunk(
            &loaded.runtime,
            &embeddings,
            &mut decoder_state,
            VisitEvaluation::Deferred,
            &mut ForwardObservations::default(),
            &mut PerformanceAttribution::disabled(),
        )
        .expect("the deferred forward builds");
    let mut arrays_to_evaluate = loaded.model.decoder_state_arrays(&decoder_state);
    // Six arrays a visit: keys, values and four convolution windows.
    assert_eq!(
        arrays_to_evaluate.len(),
        48 * 6,
        "every visit wrote its state"
    );
    arrays_to_evaluate.push(&final_rows);
    loaded
        .runtime
        .evaluate_arrays(&arrays_to_evaluate)
        .expect("the deferred forward evaluates");
    let distance = row_distance(&float32_values(loaded, &final_rows), whole_rows);
    eprintln!(
        "[inkling2-parts] deferred evaluation: {}",
        distance.summary()
    );
    assert!(
        distance.is_within_rounding_spread(),
        "a deferred forward must match the visit-by-visit forward"
    );
}

/// The negative: a suffix read without its prefix must not pass for the
/// real continuation, or the comparison above would prove nothing.
fn assert_a_missing_prefix_is_noticed(
    loaded: &LoadedInkling2,
    token_ids: &[i32],
    whole_rows: &[f32],
) {
    let hidden_size = loaded.model.configuration().hidden_size as usize;
    let suffix_start = 5;
    let suffix_token_ids = &token_ids[suffix_start..];
    let suffix_rows = forward_in_parts(loaded, suffix_token_ids, &[suffix_token_ids.len()]);
    let distance = row_distance(&suffix_rows, &whole_rows[suffix_start * hidden_size..]);
    eprintln!(
        "[inkling2-parts] suffix without its prefix: {}",
        distance.summary()
    );
    assert!(
        !distance.is_within_rounding_spread(),
        "a suffix read without its prefix must differ from the continuation"
    );
}

#[tokio::test]
#[ignore = "loads Inkling 2 Mini, reads 1,300 tokens in chunks and decodes a greedy reply"]
#[file_serial]
async fn should_follow_a_long_prompt_with_the_reference_reply() {
    timeout(JOURNEY_BUDGET, assert_the_reply_matches_the_reference())
        .await
        .expect("the Inkling 2 reply journey must finish within its budget");
}

async fn assert_the_reply_matches_the_reference() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let loaded = load_inkling2();
    let long_prompt = &reference_fixture()["long_prompt"];
    let prompt_token_ids = integers(&long_prompt["token_ids"]);
    let reference_reply = integers(&long_prompt["reply_token_ids"]);
    let chunk_token_count = long_prompt["prompt_chunk_token_count"]
        .as_u64()
        .expect("the fixture states its prompt chunk") as usize;
    let mut decoder_state = empty_decoder_state(&loaded);
    let mut last_logits = Vec::new();
    for prompt_chunk in prompt_token_ids.chunks(chunk_token_count) {
        let chunk_rows = forward_tokens(
            &loaded,
            prompt_chunk,
            &mut decoder_state,
            &mut ForwardObservations::default(),
        );
        last_logits = last_token_logits(&loaded, &chunk_rows);
    }
    assert_top_logits_match(&last_logits, &long_prompt["top_logits_after_prompt"]);
    let mut reply_token_ids = Vec::with_capacity(reference_reply.len());
    for _ in 0..reference_reply.len() {
        let chosen_token_id = highest_scoring_token(&last_logits);
        reply_token_ids.push(chosen_token_id);
        let token_rows = forward_tokens(
            &loaded,
            &[chosen_token_id],
            &mut decoder_state,
            &mut ForwardObservations::default(),
        );
        last_logits = last_token_logits(&loaded, &token_rows);
    }
    eprintln!("[inkling2-reply] chosen={reply_token_ids:?}");
    assert_eq!(
        reply_token_ids, reference_reply,
        "the forward must write the reference's greedy reply"
    );
}

/// The reference's five highest logits after the prompt must be this
/// forward's too, each within a quarter of a logit: enough room for the
/// rounding spread, far less than the gap to a wrong forward.
fn assert_top_logits_match(logits: &[f32], reference_top_logits: &serde_json::Value) {
    let reference_top_logits = reference_top_logits
        .as_array()
        .expect("the fixture lists its top logits");
    for reference_logit in reference_top_logits {
        let token_id = reference_logit["token_id"].as_u64().expect("a token id") as usize;
        let expected = reference_logit["logit"].as_f64().expect("a logit") as f32;
        eprintln!(
            "[inkling2-reply] token {token_id}: logit {:.4} reference {expected:.4}",
            logits[token_id]
        );
        assert!(
            (logits[token_id] - expected).abs() <= 0.25,
            "token {token_id}: logit {} is not the reference's {expected}",
            logits[token_id]
        );
    }
}

fn reference_last_token_rows(loaded: &LoadedInkling2) -> Vec<f32> {
    let rows_file = File::open(REFERENCE_ROWS_FILE).expect("the reference rows file opens");
    loaded
        .runtime
        .load_safetensors(rows_file, None)
        .expect("the reference rows load")
        .tensor("last_token_rows")
        .expect("the reference rows are present")
        .to_vec_f32()
        .expect("the reference rows read back")
}

fn empty_decoder_state(loaded: &LoadedInkling2) -> RequestDecoderStateStack {
    RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(
        loaded.model.decoder_state_layout(),
    )
    .expect("the visit layout builds a decoder state")
}

/// Reads `token_ids` as one chunk on top of whatever `decoder_state` holds.
fn forward_tokens(
    loaded: &LoadedInkling2,
    token_ids: &[i32],
    decoder_state: &mut RequestDecoderStateStack,
    observations: &mut ForwardObservations,
) -> MlxArray {
    let embeddings = loaded
        .model
        .embed_tokens(&loaded.runtime, token_ids)
        .expect("the tokens embed");
    loaded
        .model
        .forward_chunk(
            &loaded.runtime,
            &embeddings,
            decoder_state,
            VisitEvaluation::AfterEachVisit,
            observations,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("the forward runs")
}

/// Reads the prompt in consecutive parts of the given lengths and returns
/// every part's final rows joined in token order.
fn forward_in_parts(
    loaded: &LoadedInkling2,
    token_ids: &[i32],
    part_lengths: &[usize],
) -> Vec<f32> {
    let mut decoder_state = empty_decoder_state(loaded);
    let mut joined_rows = Vec::new();
    let mut part_start = 0;
    for part_length in part_lengths {
        let part_rows = forward_tokens(
            loaded,
            &token_ids[part_start..part_start + part_length],
            &mut decoder_state,
            &mut ForwardObservations::default(),
        );
        joined_rows.extend(float32_values(loaded, &part_rows));
        part_start += part_length;
    }
    assert_eq!(part_start, token_ids.len(), "the parts cover the prompt");
    joined_rows
}

fn float32_values(loaded: &LoadedInkling2, rows: &MlxArray) -> Vec<f32> {
    loaded
        .runtime
        .astype(rows, MlxDtype::Float32)
        .expect("the rows widen")
        .to_vec_f32()
        .expect("the rows read back")
}

fn greedy_tokens(loaded: &LoadedInkling2, final_rows: &MlxArray) -> Vec<i32> {
    let logits = loaded
        .model
        .scored_logits(&loaded.runtime, final_rows)
        .expect("the logits build");
    let chosen = loaded
        .runtime
        .argmax_axis(&logits, -1)
        .expect("the argmax builds");
    loaded
        .runtime
        .astype(&chosen, MlxDtype::Int32)
        .expect("the token ids cast")
        .to_vec_i32()
        .expect("the token ids read back")
}

/// The highest-scoring token of each row of `[tokens * hidden]` values.
fn greedy_tokens_of_values(loaded: &LoadedInkling2, final_row_values: &[f32]) -> Vec<i32> {
    let hidden_size = loaded.model.configuration().hidden_size;
    let token_count = final_row_values.len() as i32 / hidden_size;
    let final_rows = loaded
        .runtime
        .array_from_f32(final_row_values, &[1, token_count, hidden_size])
        .expect("the rows rebuild");
    let final_rows = loaded
        .runtime
        .astype(&final_rows, MlxDtype::BFloat16)
        .expect("the rows narrow");
    greedy_tokens(loaded, &final_rows)
}

/// The scored logits of the chunk's last token.
fn last_token_logits(loaded: &LoadedInkling2, chunk_rows: &MlxArray) -> Vec<f32> {
    let logits = loaded
        .model
        .scored_logits(&loaded.runtime, chunk_rows)
        .expect("the logits build")
        .to_vec_f32()
        .expect("the logits read back");
    let vocabulary_size = loaded.model.configuration().scored_vocabulary_size as usize;
    logits[logits.len() - vocabulary_size..].to_vec()
}

fn highest_scoring_token(logits: &[f32]) -> i32 {
    let mut best_token_id = 0;
    for (token_id, logit) in logits.iter().enumerate() {
        if *logit > logits[best_token_id] {
            best_token_id = token_id;
        }
    }
    best_token_id as i32
}

fn row_distance(produced: &[f32], reference: &[f32]) -> RowDistance {
    assert_eq!(produced.len(), reference.len(), "the rows have one size");
    let mut worst_gap = 0.0_f32;
    let mut gap_total = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut produced_energy = 0.0_f64;
    let mut reference_energy = 0.0_f64;
    for (produced_value, reference_value) in produced.iter().zip(reference) {
        let gap = (produced_value - reference_value).abs();
        worst_gap = worst_gap.max(gap);
        gap_total += f64::from(gap);
        dot += f64::from(*produced_value) * f64::from(*reference_value);
        produced_energy += f64::from(*produced_value).powi(2);
        reference_energy += f64::from(*reference_value).powi(2);
    }
    RowDistance {
        worst_gap,
        mean_gap: (gap_total / produced.len() as f64) as f32,
        cosine: dot / (produced_energy.sqrt() * reference_energy.sqrt()),
    }
}

fn integers(token_id_list: &serde_json::Value) -> Vec<i32> {
    let mut flat = Vec::new();
    flatten_integers(token_id_list, &mut flat);
    flat
}

fn flatten_integers(nested: &serde_json::Value, flat: &mut Vec<i32>) {
    match nested {
        serde_json::Value::Array(entries) => {
            for entry in entries {
                flatten_integers(entry, flat);
            }
        }
        serde_json::Value::Number(number) => {
            flat.push(
                number
                    .as_i64()
                    .and_then(|id| i32::try_from(id).ok())
                    .expect("a token id"),
            );
        }
        _ => {}
    }
}
