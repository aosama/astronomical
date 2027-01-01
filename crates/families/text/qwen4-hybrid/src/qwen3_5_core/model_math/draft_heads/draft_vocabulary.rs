//! Narrowed `Qwen3_5DenseProjection` draft vocabulary wrapper for `qwen4-hybrid`,
//! backed by shared shortlist planning in `text_generation::speculative::draft_vocabulary`.

use std::sync::Arc;

use engine_core::speculative_decoding::dflash_drafter::StaticShortlistLookup;
use mlx_bridge::MlxArray;
use model_primitives::row_batched_matmul::{RegisterOrderedWeight, RowBatchedMatmulKernels};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
pub use text_generation::speculative::draft_vocabulary::{
    BPE_BASE_TOKEN_LIMIT, COMPACT_BPE_BASE_TOKEN_LIMIT, COMPACT_CODE_TOKEN_LIMIT,
    EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES, draft_shortlist_limits_for_headroom,
    expand_shortlist_with_bpe_base_tokens, expand_shortlist_with_bpe_base_tokens_up_to,
    has_ample_headroom_for_expanded_shortlist, ranked_code_token_ids,
};
use text_generation::speculative::draft_vocabulary::{
    evaluate_shortlist_head_and_lookup, validate_shortlist_token_ids,
};

use crate::qwen3_5_core::model::register_ordered_projections::convert_projection_to_register_order;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::dense_projection::{
    Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};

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

/// Gathers `token_ids` rows from `output_head` (bound or register-ordered) and
/// optionally converts narrowed 4-bit group-64 or 2-bit group-128 heads to
/// register order.
pub fn gather_draft_vocabulary(
    runtime: &MlxRuntime,
    output_head: &Qwen3_5DenseProjection,
    token_ids: Vec<u32>,
    vocabulary_size: usize,
    register_ordered_kernels: Option<&RowBatchedMatmulKernels>,
) -> Result<Option<DraftVocabulary>, MlxRuntimeError> {
    validate_shortlist_token_ids(&token_ids, vocabulary_size)?;
    let signed_token_ids: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let Some(mut narrowed_projection) =
        gather_narrowed_projection(runtime, output_head, &signed_token_ids)?
    else {
        return Ok(None);
    };
    if let Some(kernels) = register_ordered_kernels {
        convert_projection_to_register_order(runtime, kernels, &mut narrowed_projection).map_err(
            |conversion_error| MlxRuntimeError::RuntimeOperation {
                operation: "convert draft vocabulary output head to register order",
                description: conversion_error.to_string(),
            },
        )?;
    }
    let mut head_arrays = Vec::new();
    narrowed_projection.append_array_references(&mut head_arrays);
    let (device_token_ids, static_lookup, payload_byte_count) =
        evaluate_shortlist_head_and_lookup(runtime, &token_ids, vocabulary_size, &head_arrays)?;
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
            gather_from_register_ordered(runtime, converted, signed_token_ids)
        }
        Qwen3_5ProjectionStorage::FusedIntoParent => Ok(None),
    }
}

fn gather_from_register_ordered(
    runtime: &MlxRuntime,
    converted: &RegisterOrderedWeight,
    signed_token_ids: &[i32],
) -> Result<Option<Qwen3_5DenseProjection>, MlxRuntimeError> {
    let restored =
        converted
            .restored_rows(runtime, signed_token_ids)
            .map_err(|restoration_error| MlxRuntimeError::RuntimeOperation {
                operation: "gather draft vocabulary rows from register-ordered output head",
                description: restoration_error.to_string(),
            })?;
    let gathered_weights = Qwen3_5AffineWeights::Quantized {
        packed_weight: restored.packed_weight,
        quantization_scales: restored.scales,
        quantization_biases: restored.biases,
        quantization_bits: converted.format.bits(),
        quantization_group_size: converted.format.group_size(),
    };
    Ok(Some(Qwen3_5DenseProjection::named(
        DRAFT_OUTPUT_HEAD_MODULE_NAME,
        gathered_weights,
    )))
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
    };
    Ok(Some(Qwen3_5DenseProjection::named(
        DRAFT_OUTPUT_HEAD_MODULE_NAME,
        gathered_weights,
    )))
}
