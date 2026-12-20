//! The rows of a model's output head that a drafting head scores.
//!
//! A draft step hands the head's last row to the model's output head, which
//! reads every one of its rows: on Tiel Coder 248,320 rows of 2,048 at 8
//! bits, about 500 MB, 2.07 ms a draft step. Code uses few of them: the
//! 32,768 most frequent tokens of public source code
//! (`registry/draft_vocabulary/code_tokens.json`, built by `cargo xtask
//! draft-vocabulary`) cover 93 to 99% of held-out code, and scoring only
//! those rows took 0.40 ms (`cargo measure draft-output-head-rows-verdict`).
//!
//! Only the drafts use these rows (paired with BPE base-token expansion and a
//! dynamic per-session context ring for DFlash2, issue #3172). The target still scores every row of its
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
use std::sync::Arc;

use engine_core::speculative_decoding::dflash_drafter::StaticShortlistLookup;
use mlx_bridge::MlxArray;
use model_primitives::row_batched_matmul::{RegisterOrderedWeight, RowBatchedMatmulKernels};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::dense_projection::{
    Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};

/// The ranked token strings, most frequent first.
const RANKED_CODE_TOKENS_DOCUMENT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../registry/draft_vocabulary/code_tokens.json"
));
/// Below this share of the list found in a model's vocabulary, the list was
/// built for another tokenizer, and drafting keeps the whole output head.
const MINIMUM_MAPPED_SHARE: f64 = 0.95;
/// Lowest BPE merge-order token IDs merged into the static shortlist so prose,
/// chat, and general-domain turns keep near-full acceptance alongside code.
const BPE_BASE_TOKEN_LIMIT: usize = 16_384;
/// Aligns the static shortlist row count to a register-ordered tile boundary.
const SHORTLIST_ROW_ALIGNMENT: usize = 64;
const DRAFT_OUTPUT_HEAD_MODULE_NAME: &str = "draft_vocabulary.output_head";

/// The output head's rows a draft scores, and the token id each row stands
/// for, in row order.
#[derive(Debug)]
pub struct DraftVocabulary {
    pub token_ids: Vec<u32>,
    /// `[token_ids.len()]` uint32 device copy for zero-host-sync top-k remapping.
    pub device_token_ids: MlxArray,
    /// O(1) static membership table shared across per-request dynamic context rings.
    pub static_lookup: Arc<StaticShortlistLookup>,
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

/// Extends `token_ids` with the lowest `BPE_BASE_TOKEN_LIMIT` BPE merge-order
/// token IDs not already listed (covering general prose/chat alongside code
/// tokens) and pads up to the next `SHORTLIST_ROW_ALIGNMENT` multiple using
/// subsequent BPE IDs so register-ordered conversion always tiles cleanly.
#[must_use]
pub fn expand_shortlist_with_bpe_base_tokens(
    mut token_ids: Vec<u32>,
    output_row_count: usize,
) -> Vec<u32> {
    let mut present = vec![false; output_row_count];
    for &token_id in &token_ids {
        if let Some(slot) = present.get_mut(token_id as usize) {
            *slot = true;
        }
    }
    let base_limit = BPE_BASE_TOKEN_LIMIT.min(output_row_count);
    for (candidate_id, is_present) in present.iter_mut().enumerate().take(base_limit) {
        if !*is_present {
            *is_present = true;
            token_ids.push(candidate_id as u32);
        }
    }
    let aligned_len = token_ids
        .len()
        .next_multiple_of(SHORTLIST_ROW_ALIGNMENT)
        .min(output_row_count);
    for (candidate_id, is_present) in present
        .iter_mut()
        .enumerate()
        .take(output_row_count)
        .skip(base_limit)
    {
        if token_ids.len() >= aligned_len {
            break;
        }
        if !*is_present {
            *is_present = true;
            token_ids.push(candidate_id as u32);
        }
    }
    token_ids
}

/// The rows of `output_head` for `token_ids`, gathered from either a bound
/// affine head or a register-ordered head (converting the narrowed head back
/// to register order when `register_ordered_kernels` is supplied so 15-row
/// dense DFlash2 passes stay on the matrix-unit kernel); `None` for a rotated
/// or codebook output head.
pub fn gather_draft_vocabulary(
    runtime: &MlxRuntime,
    output_head: &Qwen3_5DenseProjection,
    token_ids: Vec<u32>,
    vocabulary_size: usize,
    register_ordered_kernels: Option<&RowBatchedMatmulKernels>,
) -> Result<Option<DraftVocabulary>, MlxRuntimeError> {
    if token_ids.is_empty()
        || token_ids
            .iter()
            .any(|token_id| (*token_id as usize) >= vocabulary_size || *token_id > i32::MAX as u32)
    {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "gather draft vocabulary rows",
            description: "draft vocabulary token ids must be non-empty and within vocabulary range"
                .to_owned(),
        });
    }
    let signed_token_ids: Vec<i32> = token_ids.iter().map(|id| *id as i32).collect();
    let Some(mut narrowed_projection) =
        gather_narrowed_projection(runtime, output_head, &signed_token_ids)?
    else {
        return Ok(None);
    };
    if let Some(kernels) = register_ordered_kernels {
        convert_narrowed_projection_to_register_order(runtime, kernels, &mut narrowed_projection)?;
    }
    let device_token_ids = runtime.array_from_u32(&token_ids, &[token_ids.len() as i32])?;
    let mut tracked_arrays = Vec::new();
    narrowed_projection.append_array_references(&mut tracked_arrays);
    tracked_arrays.push(&device_token_ids);
    // Materialize gathered rows during load for all quantization widths (not
    // only 4-bit register-ordered heads) so the first draft round never pays
    // a lazy take_axis over the full output head.
    runtime.evaluate_arrays(&tracked_arrays)?;
    let payload_byte_count = tracked_arrays
        .iter()
        .map(|array| u64::try_from(array.byte_count()).unwrap_or(u64::MAX))
        .sum();
    let static_lookup = Arc::new(StaticShortlistLookup::from_token_ids(
        vocabulary_size,
        &token_ids,
    ));
    Ok(Some(DraftVocabulary {
        token_ids,
        device_token_ids,
        static_lookup,
        output_head: narrowed_projection,
        payload_byte_count,
        is_serving: true,
    }))
}

fn gather_narrowed_projection(
    runtime: &MlxRuntime,
    output_head: &Qwen3_5DenseProjection,
    signed_token_ids: &[i32],
) -> Result<Option<Qwen3_5DenseProjection>, MlxRuntimeError> {
    match &output_head.storage {
        Qwen3_5ProjectionStorage::Bound(bound_weights) => {
            gather_from_bound(runtime, bound_weights, signed_token_ids)
        }
        Qwen3_5ProjectionStorage::RegisterOrdered(converted) => {
            let restored = converted
                .restored_rows(runtime, signed_token_ids)
                .map_err(restoration_failure)?;
            Ok(Some(Qwen3_5DenseProjection::named(
                DRAFT_OUTPUT_HEAD_MODULE_NAME,
                Qwen3_5AffineWeights::Quantized {
                    packed_weight: restored.packed_weight,
                    quantization_scales: restored.scales,
                    quantization_biases: restored.biases,
                    quantization_bits: converted.format.bits(),
                    quantization_group_size: converted.format.group_size(),
                },
            )))
        }
        Qwen3_5ProjectionStorage::HadamardRotated(_)
        | Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(_)
        | Qwen3_5ProjectionStorage::FusedIntoParent => Ok(None),
    }
}

fn gather_from_bound(
    runtime: &MlxRuntime,
    bound_weights: &Qwen3_5AffineWeights,
    signed_token_ids: &[i32],
) -> Result<Option<Qwen3_5DenseProjection>, MlxRuntimeError> {
    let row_indices = runtime.array_from_i32(signed_token_ids, &[signed_token_ids.len() as i32])?;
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
        Qwen3_5AffineWeights::Unquantized { weight } => Qwen3_5AffineWeights::Unquantized {
            weight: runtime.take_axis(weight, &row_indices, 0)?,
        },
        Qwen3_5AffineWeights::Jangtq2Codebook { .. } => return Ok(None),
    };
    Ok(Some(Qwen3_5DenseProjection::named(
        DRAFT_OUTPUT_HEAD_MODULE_NAME,
        gathered_weights,
    )))
}

const DRAFT_HEAD_REGISTER_ORDER_BITS: i32 = 4;
const DRAFT_HEAD_REGISTER_ORDER_GROUP_SIZE: i32 = 64;

fn convert_narrowed_projection_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut Qwen3_5DenseProjection,
) -> Result<(), MlxRuntimeError> {
    let Some(bound_weights) = projection.bound() else {
        return Ok(());
    };
    let converted = match bound_weights {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits: DRAFT_HEAD_REGISTER_ORDER_BITS,
            quantization_group_size: DRAFT_HEAD_REGISTER_ORDER_GROUP_SIZE,
        } => RegisterOrderedWeight::convert(
            runtime,
            kernels,
            packed_weight,
            quantization_scales,
            quantization_biases,
        )
        .ok(),
        // Requantize wider (>4-bit) or unquantized narrowed draft heads (such
        // as Qwen 4's 6-bit or Tiel's 8-bit lm_head) to 4-bit group-64 register
        // order. Only the drafter reads `draft_vocabulary`; the target's full
        // `language_model_head_weights` stays untouched so target exactness is
        // preserved while shrinking drafter head memory and bandwidth.
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits,
            quantization_group_size,
        } if *quantization_bits > DRAFT_HEAD_REGISTER_ORDER_BITS => {
            let dequantized = runtime.dequantize_affine(
                packed_weight,
                quantization_scales,
                quantization_biases,
                *quantization_group_size,
                *quantization_bits,
            )?;
            requantize_narrowed_weight_to_register_order(runtime, kernels, &dequantized)?
        }
        Qwen3_5AffineWeights::Unquantized { weight } => {
            requantize_narrowed_weight_to_register_order(runtime, kernels, weight)?
        }
        Qwen3_5AffineWeights::Quantized { .. } | Qwen3_5AffineWeights::Jangtq2Codebook { .. } => {
            None
        }
    };
    if let Some(converted) = converted {
        runtime.evaluate_arrays(&[&converted.codes, &converted.scale_bias_words])?;
        projection.storage = Qwen3_5ProjectionStorage::RegisterOrdered(converted);
    }
    Ok(())
}

fn requantize_narrowed_weight_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    weight: &MlxArray,
) -> Result<Option<RegisterOrderedWeight>, MlxRuntimeError> {
    let weight_bf16 = if weight.dtype() == mlx_bridge::MlxDtype::BFloat16 {
        weight.retain()?
    } else {
        runtime.astype(weight, mlx_bridge::MlxDtype::BFloat16)?
    };
    let (packed_weight, scales, biases) = runtime.quantize_affine(
        &weight_bf16,
        DRAFT_HEAD_REGISTER_ORDER_GROUP_SIZE,
        DRAFT_HEAD_REGISTER_ORDER_BITS,
    )?;
    Ok(RegisterOrderedWeight::convert(runtime, kernels, &packed_weight, &scales, &biases).ok())
}

fn restoration_failure(
    restoration_error: model_primitives::row_batched_matmul::RowBatchedProjectionError,
) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "gather draft vocabulary rows from register-ordered output head",
        description: restoration_error.to_string(),
    }
}

#[cfg(test)]
#[path = "draft_vocabulary_tests.rs"]
mod draft_vocabulary_tests;
