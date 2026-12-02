//! The rows of a model's output head that a drafting head scores.
//!
//! A draft step hands the head's last row to the model's output head, which
//! reads every one of its rows: on Tiel Coder 248,320 rows of 2,048 at 8
//! bits, about 500 MB, 2.07 ms a draft step. Code uses few of them: the
//! 32,768 most frequent tokens of public source code
//! (`registry/draft_vocabulary/code_tokens.json`, built by `cargo xtask
//! draft-vocabulary`) cover 93 to 99% of held-out code, and scoring only
//! those rows took 0.40 ms (`cargo measure-draft-output-head-rows-verdict`).
//!
//! Only the drafts use these rows. The target still scores every row of its
//! output head and picks every token itself, so a draft outside them is a
//! draft that is not kept, never a different reply. A drafted token is
//! drawn with the noise keyed by its own token id, as the target's is, so a
//! draft agrees with the target exactly as often as it would have over the
//! whole vocabulary whenever the target's token is among these rows.
//!
//! The list holds token strings: each model maps them through its own
//! vocabulary, and a model whose tokenizer lacks most of them drafts over
//! its whole output head as before.

use std::collections::HashMap;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;

/// The ranked token strings, most frequent first.
const RANKED_CODE_TOKENS_DOCUMENT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../registry/draft_vocabulary/code_tokens.json"
));
/// Below this share of the list found in a model's vocabulary, the list was
/// built for another tokenizer, and drafting keeps the whole output head.
const MINIMUM_MAPPED_SHARE: f64 = 0.95;
const DRAFT_OUTPUT_HEAD_MODULE_NAME: &str = "draft_vocabulary.output_head";

/// The output head's rows a draft scores, and the token id each row stands
/// for, in row order.
#[derive(Debug)]
pub struct DraftVocabulary {
    pub token_ids: Vec<u32>,
    pub output_head: Qwen3_5DenseProjection,
    /// What the gathered rows occupy while replies draft.
    pub payload_byte_count: u64,
    /// Whether drafts score these rows; off, they score the whole output
    /// head, so a measurement compares the two on one loaded model.
    pub is_serving: bool,
}

/// The token ids of the ranked code tokens in a model whose vocabulary maps
/// token strings to ids, in rank order; `None` when too few are found or an
/// id is outside the output head's `output_row_count` rows.
#[must_use]
pub fn ranked_code_token_ids(
    vocabulary: &HashMap<String, u32>,
    output_row_count: usize,
) -> Option<Vec<u32>> {
    let ranked_tokens = ranked_code_tokens()?;
    let mut token_ids = Vec::with_capacity(ranked_tokens.len());
    for token in &ranked_tokens {
        if let Some(token_id) = vocabulary.get(token) {
            if *token_id as usize >= output_row_count {
                return None;
            }
            token_ids.push(*token_id);
        }
    }
    let mapped_share = token_ids.len() as f64 / ranked_tokens.len().max(1) as f64;
    (mapped_share >= MINIMUM_MAPPED_SHARE).then_some(token_ids)
}

fn ranked_code_tokens() -> Option<Vec<String>> {
    let document: serde_json::Value = serde_json::from_str(RANKED_CODE_TOKENS_DOCUMENT).ok()?;
    document["ranked_tokens"]
        .as_array()?
        .iter()
        .map(|token| token.as_str().map(str::to_owned))
        .collect()
}

/// The rows of `output_head` for `token_ids`, gathered when a reply first
/// drafts; `None` for an
/// output head stored in a form whose rows cannot be gathered alone (a
/// register-ordered or rotated projection, or a codebook).
pub fn gather_draft_vocabulary(
    runtime: &MlxRuntime,
    output_head: &Qwen3_5DenseProjection,
    token_ids: Vec<u32>,
) -> Result<Option<DraftVocabulary>, MlxRuntimeError> {
    let Some(bound_weights) = output_head.bound() else {
        return Ok(None);
    };
    let signed_token_ids = token_ids
        .iter()
        .map(|token_id| *token_id as i32)
        .collect::<Vec<_>>();
    let row_indices =
        runtime.array_from_i32(&signed_token_ids, &[signed_token_ids.len() as i32])?;
    let gathered_weights = match bound_weights {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits,
            quantization_group_size,
        } => Qwen3_5AffineWeights::Quantized {
            packed_weight: runtime.take_axis(packed_weight, &row_indices, 0)?,
            quantization_scales: runtime.take_axis(quantization_scales, &row_indices, 0)?,
            quantization_biases: runtime.take_axis(quantization_biases, &row_indices, 0)?,
            quantization_bits: *quantization_bits,
            quantization_group_size: *quantization_group_size,
        },
        Qwen3_5AffineWeights::NativeBfloat16 { weight } => Qwen3_5AffineWeights::NativeBfloat16 {
            weight: runtime.take_axis(weight, &row_indices, 0)?,
        },
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => return Ok(None),
    };
    // Left lazy, as a hosted head's weights are: a model whose head drafts
    // nothing by default holds no copy of these rows until a reply drafts,
    // and the memory ledger counts them only while replies draft.
    let gathered_arrays = gathered_array_references(&gathered_weights);
    let payload_byte_count = gathered_arrays
        .iter()
        .map(|array| u64::try_from(array.byte_count()).unwrap_or(u64::MAX))
        .sum();
    Ok(Some(DraftVocabulary {
        token_ids,
        output_head: Qwen3_5DenseProjection::named(DRAFT_OUTPUT_HEAD_MODULE_NAME, gathered_weights),
        payload_byte_count,
        is_serving: true,
    }))
}

fn gathered_array_references(gathered_weights: &Qwen3_5AffineWeights) -> Vec<&MlxArray> {
    match gathered_weights {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            ..
        } => vec![packed_weight, quantization_scales, quantization_biases],
        Qwen3_5AffineWeights::NativeBfloat16 { weight } => vec![weight],
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => Vec::new(),
    }
}

#[cfg(test)]
#[path = "draft_vocabulary_tests.rs"]
mod draft_vocabulary_tests;
