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
use std::rc::Rc;
use std::sync::Arc;

use engine_core::speculative_decoding::dflash_drafter::StaticShortlistLookup;
use mlx_bridge::MlxArray;
use model_primitives::row_batched_matmul::{RegisterOrderedWeight, RowBatchedMatmulKernels};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::model::register_ordered_projections::convert_projection_to_register_order;
use crate::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::model_math::dense_projection::{
    HadamardRotatedWeights, Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};
use crate::model_math::hadamard_rotation::HadamardRotation;

/// The ranked token strings, most frequent first.
const RANKED_CODE_TOKENS_DOCUMENT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../registry/draft_vocabulary/code_tokens.json"
));
/// Below this share of the list found in a model's vocabulary, the list was
/// built for another tokenizer, and drafting keeps the whole output head.
const MINIMUM_MAPPED_SHARE: f64 = 0.95;
/// Lowest BPE merge-order token IDs merged into the DFlash2 static shortlist
/// when ample memory headroom exists beyond complete model residency.
/// In Qwen's cl100k-derived BPE layout, IDs `0..98,304` hold nearly the entire
/// general-domain English/prose vocabulary (taking literary prose coverage from
/// ~89.6% at 16,384 to ~99.5% at 98,304 and code coverage from ~93.7% to ~99.9%)
/// while still scoring less than 40% of a 248K output head (#3441).
pub const BPE_BASE_TOKEN_LIMIT: usize = 98_304;
/// Compact prose-balanced BPE base limit used under memory-constrained /
/// streamed MoE limits (e.g. 8 GB / 16 GB) so `draft_vocabulary` never steals
/// `astro_expert_cache` residency from routed experts (#3441).
pub const COMPACT_BPE_BASE_TOKEN_LIMIT: usize = 32_768;
/// Top ranked code tokens paired with `COMPACT_BPE_BASE_TOKEN_LIMIT` under
/// memory-constrained limits (~37,504 total rows, matching the ~78 MiB compact
/// footprint while improving both prose and code coverage over 16K + 32K).
pub const COMPACT_CODE_TOKEN_LIMIT: usize = 16_384;
/// Spare active-memory headroom (1 GiB) required beyond complete model and
/// expert residency before widening the static shortlist past its ~78 MiB
/// compact footprint (#3441).
pub const EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES: u64 = 1024 * 1024 * 1024;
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

/// Whether the configured active memory limit leaves at least
/// `EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES` free beyond the model's current
/// active weights plus any unseated MoE expert payload, allowing the static
/// draft shortlist to widen without stealing `astro_expert_cache` capacity.
#[must_use]
pub const fn has_ample_headroom_for_expanded_shortlist(
    active_memory_limit_bytes: u64,
    current_active_memory_bytes: u64,
    unseated_expert_payload_bytes: u64,
) -> bool {
    if active_memory_limit_bytes == 0 {
        return true;
    }
    let projected_resident_bytes =
        current_active_memory_bytes.saturating_add(unseated_expert_payload_bytes);
    active_memory_limit_bytes.saturating_sub(projected_resident_bytes)
        >= EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES
}

/// Returns `(code_token_limit, bpe_base_token_limit)` for a DFlash2 static
/// shortlist given `output_row_count` and whether memory headroom allows the
/// expanded prose-covering footprint (#3441).
#[must_use]
pub const fn draft_shortlist_limits_for_headroom(
    output_row_count: usize,
    has_ample_headroom: bool,
) -> (usize, usize) {
    if !has_ample_headroom {
        return (
            COMPACT_CODE_TOKEN_LIMIT,
            if COMPACT_BPE_BASE_TOKEN_LIMIT < output_row_count {
                COMPACT_BPE_BASE_TOKEN_LIMIT
            } else {
                output_row_count
            },
        );
    }
    // Keep the expanded static base within 40% of the model's output head so
    // smaller vocabularies (e.g. 151K) do not bloat past the bandwidth sweet spot.
    let forty_percent_rows = (output_row_count / 5).saturating_mul(2);
    let aligned_cap =
        (forty_percent_rows / SHORTLIST_ROW_ALIGNMENT).saturating_mul(SHORTLIST_ROW_ALIGNMENT);
    let bpe_limit = if BPE_BASE_TOKEN_LIMIT < aligned_cap {
        BPE_BASE_TOKEN_LIMIT
    } else if aligned_cap > 0 {
        aligned_cap
    } else {
        output_row_count
    };
    (usize::MAX, bpe_limit)
}

/// Extends `token_ids` with the lowest `BPE_BASE_TOKEN_LIMIT` BPE merge-order
/// token IDs not already listed (covering general prose/chat alongside code
/// tokens) and pads up to the next `SHORTLIST_ROW_ALIGNMENT` multiple using
/// subsequent BPE IDs so register-ordered conversion always tiles cleanly.
#[must_use]
pub fn expand_shortlist_with_bpe_base_tokens(
    token_ids: Vec<u32>,
    output_row_count: usize,
) -> Vec<u32> {
    expand_shortlist_with_bpe_base_tokens_up_to(token_ids, output_row_count, BPE_BASE_TOKEN_LIMIT)
}

/// Extends `token_ids` with the lowest `bpe_base_token_limit` BPE merge-order
/// token IDs not already listed and aligns to `SHORTLIST_ROW_ALIGNMENT`.
#[must_use]
pub fn expand_shortlist_with_bpe_base_tokens_up_to(
    mut token_ids: Vec<u32>,
    output_row_count: usize,
    bpe_base_token_limit: usize,
) -> Vec<u32> {
    let mut present = vec![false; output_row_count];
    for &token_id in &token_ids {
        if let Some(slot) = present.get_mut(token_id as usize) {
            *slot = true;
        }
    }
    let base_limit = bpe_base_token_limit.min(output_row_count);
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

/// The rows of `output_head` for `token_ids`, gathered from a bound,
/// register-ordered, or Hadamard-rotated output head (converting narrowed
/// 4-bit group-64 or 2-bit group-128 heads back to register order when
/// `register_ordered_kernels` is supplied); `None` for a codebook output head.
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
        // Only converts heads that are already 4-bit group-64 or 2-bit
        // group-128 (`Ok(0)` leaves wider 6-bit/8-bit heads untouched, since
        // requantizing them degraded drafter logit ranking and acceptance).
        convert_projection_to_register_order(runtime, kernels, &mut narrowed_projection).map_err(
            |conversion_error| MlxRuntimeError::RuntimeOperation {
                operation: "convert draft vocabulary output head to register order",
                description: conversion_error.to_string(),
            },
        )?;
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
            gather_from_bound(runtime, bound_weights, signed_token_ids, None)
        }
        Qwen3_5ProjectionStorage::RegisterOrdered(converted) => {
            gather_from_register_ordered(runtime, converted, signed_token_ids, None)
        }
        Qwen3_5ProjectionStorage::HadamardRotated(rotated) => gather_from_bound(
            runtime,
            &rotated.weights,
            signed_token_ids,
            Some(Rc::clone(&rotated.rotation)),
        ),
        Qwen3_5ProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
            gather_from_register_ordered(
                runtime,
                &rotated.weight,
                signed_token_ids,
                Some(Rc::clone(&rotated.rotation)),
            )
        }
        Qwen3_5ProjectionStorage::FusedIntoParent => Ok(None),
    }
}

fn gather_from_register_ordered(
    runtime: &MlxRuntime,
    converted: &RegisterOrderedWeight,
    signed_token_ids: &[i32],
    rotation: Option<Rc<HadamardRotation>>,
) -> Result<Option<Qwen3_5DenseProjection>, MlxRuntimeError> {
    let restored = converted
        .restored_rows(runtime, signed_token_ids)
        .map_err(restoration_failure)?;
    let gathered_weights = Qwen3_5AffineWeights::Quantized {
        packed_weight: restored.packed_weight,
        quantization_scales: restored.scales,
        quantization_biases: restored.biases,
        quantization_bits: converted.format.bits(),
        quantization_group_size: converted.format.group_size(),
    };
    Ok(Some(wrap_draft_head_projection(gathered_weights, rotation)))
}

fn gather_from_bound(
    runtime: &MlxRuntime,
    bound_weights: &Qwen3_5AffineWeights,
    signed_token_ids: &[i32],
    rotation: Option<Rc<HadamardRotation>>,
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
    Ok(Some(wrap_draft_head_projection(gathered_weights, rotation)))
}

fn wrap_draft_head_projection(
    weights: Qwen3_5AffineWeights,
    rotation: Option<Rc<HadamardRotation>>,
) -> Qwen3_5DenseProjection {
    match rotation {
        Some(rotation) => Qwen3_5DenseProjection {
            module_name: DRAFT_OUTPUT_HEAD_MODULE_NAME.to_owned(),
            storage: Qwen3_5ProjectionStorage::HadamardRotated(HadamardRotatedWeights {
                weights,
                rotation,
            }),
        },
        None => Qwen3_5DenseProjection::named(DRAFT_OUTPUT_HEAD_MODULE_NAME, weights),
    }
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
