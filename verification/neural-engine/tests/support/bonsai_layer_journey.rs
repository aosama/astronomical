//! What the one-layer Bonsai 2B journeys share (issue #2900): the layer's
//! residual stream split into the prompt's tokens and the reply token after
//! them, the timing line, and the verdict against the rung's cosine bar.

use std::error::Error;
use std::time::Instant;

use neural_engine::core_ml::CoreMlGraphProgram;

use super::bonsai_layer_weights::HIDDEN_CHANNELS;
use super::gated_delta_cases::{leading_token_block, token_column};
use super::graph_probe::time_predictions;

/// The bar of #2900 for a layer's output against the GPU engine's.
pub(crate) const MINIMUM_COSINE_SIMILARITY: f64 = 0.999;

/// One layer's input and the GPU's output for it, each split into the
/// prompt's tokens and the one reply token that follows them.
pub(crate) struct PromptAndReplyStreams {
    pub(crate) prompt_input: Vec<f32>,
    pub(crate) prompt_reference: Vec<f32>,
    pub(crate) reply_input: Vec<f32>,
    pub(crate) reply_reference: Vec<f32>,
}

impl PromptAndReplyStreams {
    /// Splits channel-major streams of `prompt_token_count + 1` tokens.
    pub(crate) fn split(
        layer_input: &[f32],
        gpu_layer_output: &[f32],
        prompt_token_count: usize,
    ) -> Self {
        let token_count = prompt_token_count + 1;
        Self {
            prompt_input: leading_token_block(
                layer_input,
                HIDDEN_CHANNELS,
                token_count,
                prompt_token_count,
            ),
            prompt_reference: leading_token_block(
                gpu_layer_output,
                HIDDEN_CHANNELS,
                token_count,
                prompt_token_count,
            ),
            reply_input: token_column(
                layer_input,
                HIDDEN_CHANNELS,
                token_count,
                prompt_token_count,
            ),
            reply_reference: token_column(
                gpu_layer_output,
                HIDDEN_CHANNELS,
                token_count,
                prompt_token_count,
            ),
        }
    }
}

/// Tokens `first_token..first_token + block_token_count` of a channel-major
/// `[HIDDEN_CHANNELS][token_count]` residual stream.
pub(crate) fn token_block(
    residual_stream: &[f32],
    token_count: usize,
    first_token: usize,
    block_token_count: usize,
) -> Vec<f32> {
    let mut block_values = Vec::with_capacity(HIDDEN_CHANNELS * block_token_count);
    for channel_values in residual_stream.chunks_exact(token_count) {
        block_values
            .extend_from_slice(&channel_values[first_token..first_token + block_token_count]);
    }
    block_values
}

/// Times `program` and prints, under `log_label` and `case_name`, its median
/// run and the layer's tokens a second.
pub(crate) fn print_layer_timing(
    program: &mut CoreMlGraphProgram,
    (log_label, case_name): (&str, &str),
    token_count: usize,
) -> Result<(), Box<dyn Error>> {
    let timing = time_predictions(program)?;
    eprintln!(
        "[{log_label}] {case_name}: median {:.2} ms a run, {:.0} tokens a second for this layer",
        timing.median.as_secs_f64() * 1000.0,
        token_count as f64 / timing.median.as_secs_f64()
    );
    Ok(())
}

/// Prints both cosines and requires each to reach the bar.
pub(crate) fn assert_layer_verdict(
    log_label: &str,
    prompt_cosine: f64,
    reply_cosine: f64,
    started_at: Instant,
) {
    eprintln!(
        "[{log_label}] verdict: prompt cosine {prompt_cosine:.6}, reply cosine {reply_cosine:.6} (bar {MINIMUM_COSINE_SIMILARITY}); {:.1} s in all",
        started_at.elapsed().as_secs_f64()
    );
    assert!(
        prompt_cosine >= MINIMUM_COSINE_SIMILARITY && reply_cosine >= MINIMUM_COSINE_SIMILARITY
    );
}

/// The largest |x| in a residual stream: how near fp16's range a layer runs.
pub(crate) fn largest_magnitude(stream_values: &[f32]) -> f32 {
    let mut largest = 0.0_f32;
    for stream_value in stream_values {
        largest = largest.max(stream_value.abs());
    }
    largest
}
