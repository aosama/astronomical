//! Family-neutral two-tier static + dynamic shortlist vocabulary builder for
//! DFlash2 output-head candidate scoring.
//!
//! Maps ranked code tokens from `registry/draft_vocabulary/code_tokens.json`
//! against a model's `tokenizer.json` vocabulary, expands with low BPE merge
//! token IDs bounded by available active-memory headroom, and provides
//! narrowed output-head gathering plus a shared macro for native affine heads.

use std::collections::HashMap;
#[cfg(feature = "direct-mlx")]
use std::sync::Arc;

#[cfg(feature = "direct-mlx")]
use engine_core::speculative_decoding::dflash_drafter::{SlotCandidates, StaticShortlistLookup};
#[cfg(feature = "direct-mlx")]
use mlx_bridge::MlxArray;
#[cfg(feature = "direct-mlx")]
use model_primitives::affine_concatenation::OwnedAffineWeights;
#[cfg(feature = "direct-mlx")]
use model_primitives::row_batched_matmul::{RegisterOrderedWeight, RowBatchedMatmulKernels};
#[cfg(feature = "direct-mlx")]
use runtime_integration::{MlxRuntime, MlxRuntimeError};

#[cfg(feature = "direct-mlx")]
use super::draft_round_target::ShortlistScoreRequest;
#[cfg(feature = "direct-mlx")]
use super::shortlist_candidates::{
    DraftShortlistTarget, DynamicShortlistDeviceMemo, score_shortlist_candidates,
};
#[cfg(feature = "direct-mlx")]
use crate::execution_error::TextExecutionError;
#[cfg(feature = "direct-mlx")]
use crate::layers::native_fusion::{
    NativeAffineProjection, NativeAffineProjectionStorage,
    convert_native_projection_to_register_order,
};

const CODE_SHORTLIST_REGISTRY_JSON: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../../registry/draft_vocabulary/code_tokens.json"
));
const REQUIRED_TOKENIZER_COVERAGE_RATIO: f64 = 0.95;
pub const BPE_BASE_TOKEN_LIMIT: usize = 98_304;
pub const COMPACT_BPE_BASE_TOKEN_LIMIT: usize = 32_768;
pub const COMPACT_CODE_TOKEN_LIMIT: usize = 16_384;
pub const EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES: u64 = 1 << 30;
pub const SHORTLIST_ROW_ALIGNMENT: usize = 64;
#[cfg(feature = "direct-mlx")]
const NARROWED_HEAD_NAME: &str = "draft_vocabulary.output_head";

/// Extracts `(token_string -> token_id)` entries from a Hugging Face
/// `tokenizer.json` payload (`model.vocab` plus `added_tokens`) without
/// requiring a `tokenizers` dependency in `text-generation`.
#[must_use]
pub fn extract_vocabulary_from_tokenizer_json(
    tokenizer_json_bytes: &[u8],
) -> Option<HashMap<String, u32>> {
    let parsed: serde_json::Value = serde_json::from_slice(tokenizer_json_bytes).ok()?;
    let base_map = parsed.get("model")?.get("vocab")?.as_object()?;
    let mut piece_to_id = HashMap::with_capacity(base_map.len() + 64);
    for (piece, raw_id) in base_map {
        piece_to_id.insert(piece.clone(), u32::try_from(raw_id.as_u64()?).ok()?);
    }
    if let Some(extra_entries) = parsed
        .get("added_tokens")
        .and_then(serde_json::Value::as_array)
    {
        for entry in extra_entries {
            let piece = entry.get("content").and_then(serde_json::Value::as_str);
            let id_u64 = entry.get("id").and_then(serde_json::Value::as_u64);
            if let (Some(text), Some(raw)) = (piece, id_u64)
                && let Ok(converted) = u32::try_from(raw)
            {
                piece_to_id.insert(text.to_owned(), converted);
            }
        }
    }
    (!piece_to_id.is_empty()).then_some(piece_to_id)
}

/// Maps the ranked code token list into `vocabulary`, returning `None` if
/// fewer than 95% match or any mapped ID exceeds `output_row_count`.
#[must_use]
pub fn ranked_code_token_ids(
    vocabulary: &HashMap<String, u32>,
    output_row_count: usize,
) -> Option<Vec<u32>> {
    let registry_doc: serde_json::Value =
        serde_json::from_str(CODE_SHORTLIST_REGISTRY_JSON).ok()?;
    let pieces = registry_doc.get("ranked_tokens")?.as_array()?;
    let mut resolved = Vec::with_capacity(pieces.len());
    for entry in pieces {
        if let Some(&id) = vocabulary.get(entry.as_str()?) {
            if (id as usize) >= output_row_count {
                return None;
            }
            resolved.push(id);
        }
    }
    ((resolved.len() as f64) >= (pieces.len().max(1) as f64) * REQUIRED_TOKENIZER_COVERAGE_RATIO)
        .then_some(resolved)
}

/// Returns whether active memory leaves at least `1 GiB` spare headroom beyond
/// current weights and any unseated MoE expert payload.
#[must_use]
pub const fn has_ample_headroom_for_expanded_shortlist(
    active_limit_bytes: u64,
    active_allocated_bytes: u64,
    unseated_expert_bytes: u64,
) -> bool {
    active_limit_bytes == 0
        || active_limit_bytes
            .saturating_sub(active_allocated_bytes.saturating_add(unseated_expert_bytes))
            >= EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES
}

/// Returns `(code_token_limit, bpe_base_token_limit)` for the given output
/// vocabulary size and memory headroom.
#[must_use]
pub const fn draft_shortlist_limits_for_headroom(
    vocabulary_rows: usize,
    ample_headroom: bool,
) -> (usize, usize) {
    if !ample_headroom {
        let compact_bpe = if COMPACT_BPE_BASE_TOKEN_LIMIT < vocabulary_rows {
            COMPACT_BPE_BASE_TOKEN_LIMIT
        } else {
            vocabulary_rows
        };
        return (COMPACT_CODE_TOKEN_LIMIT, compact_bpe);
    }
    let two_fifths = (vocabulary_rows / 5).saturating_mul(2);
    let tile_capped =
        (two_fifths / SHORTLIST_ROW_ALIGNMENT).saturating_mul(SHORTLIST_ROW_ALIGNMENT);
    let expanded_bpe = if tile_capped == 0 {
        vocabulary_rows
    } else if BPE_BASE_TOKEN_LIMIT < tile_capped {
        BPE_BASE_TOKEN_LIMIT
    } else {
        tile_capped
    };
    (usize::MAX, expanded_bpe)
}

/// Extends `seed_token_ids` with unlisted low BPE token IDs up to
/// [`BPE_BASE_TOKEN_LIMIT`] and aligns the final count to 64 rows.
#[must_use]
pub fn expand_shortlist_with_bpe_base_tokens(
    seed_token_ids: Vec<u32>,
    vocabulary_rows: usize,
) -> Vec<u32> {
    expand_shortlist_with_bpe_base_tokens_up_to(
        seed_token_ids,
        vocabulary_rows,
        BPE_BASE_TOKEN_LIMIT,
    )
}

/// Extends `seed_token_ids` with unlisted low BPE token IDs up to
/// `bpe_base_limit` and aligns the final count to 64 rows.
#[must_use]
pub fn expand_shortlist_with_bpe_base_tokens_up_to(
    seed_token_ids: Vec<u32>,
    vocabulary_rows: usize,
    bpe_base_limit: usize,
) -> Vec<u32> {
    if vocabulary_rows == 0 {
        return Vec::new();
    }
    let mut seen_flags = vec![false; vocabulary_rows];
    let mut shortlist =
        Vec::with_capacity(seed_token_ids.len() + bpe_base_limit.min(vocabulary_rows));
    for candidate in seed_token_ids {
        if let Some(flag) = seen_flags.get_mut(candidate as usize)
            && !*flag
        {
            *flag = true;
            shortlist.push(candidate);
        }
    }
    let clamped_base = bpe_base_limit.min(vocabulary_rows);
    append_unseen_range(&mut shortlist, &mut seen_flags, 0..clamped_base, usize::MAX);
    let padded_target = shortlist
        .len()
        .next_multiple_of(SHORTLIST_ROW_ALIGNMENT)
        .min(vocabulary_rows);
    append_unseen_range(
        &mut shortlist,
        &mut seen_flags,
        clamped_base..vocabulary_rows,
        padded_target,
    );
    shortlist
}

fn append_unseen_range(
    shortlist: &mut Vec<u32>,
    seen_flags: &mut [bool],
    id_range: std::ops::Range<usize>,
    stop_len: usize,
) {
    for token_index in id_range {
        if shortlist.len() >= stop_len {
            break;
        }
        if !seen_flags[token_index] {
            seen_flags[token_index] = true;
            shortlist.push(token_index as u32);
        }
    }
}

/// Resolves the complete static shortlist token ID slice from `tokenizer_json`
/// and headroom facts, returning `None` if the shortlist would cover `>= 85%`
/// of a tiny vocabulary or the tokenizer lacks the ranked code tokens.
#[must_use]
pub fn resolve_shortlist_token_ids_from_tokenizer_json(
    tokenizer_json_bytes: &[u8],
    output_row_count: usize,
    has_ample_headroom: bool,
) -> Option<Vec<u32>> {
    let vocabulary = extract_vocabulary_from_tokenizer_json(tokenizer_json_bytes)?;
    let mut code_ids = ranked_code_token_ids(&vocabulary, output_row_count)?;
    let (code_limit, bpe_limit) =
        draft_shortlist_limits_for_headroom(output_row_count, has_ample_headroom);
    code_ids.truncate(code_limit);
    let merged = expand_shortlist_with_bpe_base_tokens_up_to(code_ids, output_row_count, bpe_limit);
    (!merged.is_empty() && merged.len().saturating_mul(20) < output_row_count.saturating_mul(17))
        .then_some(merged)
}

const DRAFTER_HOT_VOCAB_FILENAMES: &[&str] = &["hot_vocab_64k_v2.json", "hot_vocab.json"];
const MAXIMUM_HOT_VOCAB_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Parses a drafter-shipped hot-vocabulary JSON (`{"token_ids": [...]}`),
/// deduplicating while preserving order and rejecting empty, out-of-range, or
/// oversized (`>= 85%` of `vocabulary_size`) lists.
#[must_use]
pub fn parse_hot_vocab_token_ids_json(
    hot_vocab_json_bytes: &[u8],
    vocabulary_size: usize,
) -> Option<Vec<u32>> {
    if vocabulary_size == 0 {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_slice(hot_vocab_json_bytes).ok()?;
    let raw_ids = parsed.get("token_ids")?.as_array()?;
    let mut seen = vec![false; vocabulary_size];
    let mut token_ids = Vec::with_capacity(raw_ids.len());
    for entry in raw_ids {
        let token_id = u32::try_from(entry.as_u64()?).ok()?;
        let index = usize::try_from(token_id).ok()?;
        if index >= vocabulary_size || token_id > i32::MAX as u32 {
            return None;
        }
        if !seen[index] {
            seen[index] = true;
            token_ids.push(token_id);
        }
    }
    (!token_ids.is_empty()
        && token_ids.len().saturating_mul(20) < vocabulary_size.saturating_mul(17))
    .then_some(token_ids)
}

/// Loads a drafter-curated static hot vocabulary (`hot_vocab_64k_v2.json` or
/// `hot_vocab.json`) from `drafter_directory` when present and valid.
#[must_use]
pub fn load_drafter_hot_vocab_token_ids(
    drafter_directory: &std::path::Path,
    vocabulary_size: usize,
) -> Option<Vec<u32>> {
    for file_name in DRAFTER_HOT_VOCAB_FILENAMES {
        let path = drafter_directory.join(file_name);
        let Ok(metadata) = std::fs::metadata(&path) else {
            continue;
        };
        if metadata.len() == 0 || metadata.len() > MAXIMUM_HOT_VOCAB_JSON_BYTES {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if let Some(token_ids) = parse_hot_vocab_token_ids_json(&bytes, vocabulary_size) {
            return Some(token_ids);
        }
    }
    None
}

/// Samples current MLX active memory and resolves shortlist token IDs when
/// `tokenizer_json_bytes` is provided.
#[cfg(feature = "direct-mlx")]
#[must_use]
pub fn resolve_model_shortlist_token_ids(
    runtime: &MlxRuntime,
    tokenizer_json_bytes: Option<&[u8]>,
    vocabulary_size: usize,
    active_memory_limit_bytes: usize,
    unseated_expert_bytes: u64,
) -> Option<Vec<u32>> {
    let json_bytes = tokenizer_json_bytes?;
    let active_bytes = runtime
        .memory_snapshot()
        .ok()
        .and_then(|snap| u64::try_from(snap.active_memory_bytes()).ok())
        .unwrap_or(0);
    let limit_u64 = u64::try_from(active_memory_limit_bytes).unwrap_or(u64::MAX);
    let ample =
        has_ample_headroom_for_expanded_shortlist(limit_u64, active_bytes, unseated_expert_bytes);
    resolve_shortlist_token_ids_from_tokenizer_json(json_bytes, vocabulary_size, ample)
}

/// Narrowed static shortlist output head parameterized over a family's
/// projection container (`NativeAffineProjection` or `PrismProjection`).
#[cfg(feature = "direct-mlx")]
#[derive(Debug)]
pub struct GenericDraftVocabulary<Head> {
    pub shortlist_head: Head,
    pub gpu_token_ids: MlxArray,
    pub lookup_table: Arc<StaticShortlistLookup>,
    pub selected_token_ids: Vec<u32>,
    pub resident_bytes: u64,
    pub enabled_for_serving: bool,
}

#[cfg(feature = "direct-mlx")]
impl<Head> GenericDraftVocabulary<Head> {
    #[must_use]
    pub fn active_lookup(&self) -> Option<Arc<StaticShortlistLookup>> {
        self.enabled_for_serving
            .then(|| Arc::clone(&self.lookup_table))
    }
}

/// Narrowed static shortlist output head for native (unrotated) affine models.
#[cfg(feature = "direct-mlx")]
pub type NativeDraftVocabulary = GenericDraftVocabulary<NativeAffineProjection>;

/// Evaluates `head_arrays` alongside an uploaded `[token_ids.len()]` uint32
/// ID table and returns `(gpu_token_ids, lookup_table, resident_bytes)`.
#[cfg(feature = "direct-mlx")]
pub fn evaluate_shortlist_head_and_lookup(
    runtime: &MlxRuntime,
    token_ids: &[u32],
    vocabulary_size: usize,
    head_arrays: &[&MlxArray],
) -> Result<(MlxArray, Arc<StaticShortlistLookup>, u64), MlxRuntimeError> {
    let gpu_token_ids = runtime.array_from_u32(token_ids, &[token_ids.len() as i32])?;
    let mut all_arrays: Vec<&MlxArray> = head_arrays.to_vec();
    all_arrays.push(&gpu_token_ids);
    runtime.evaluate_arrays(&all_arrays)?;
    let resident_bytes = all_arrays.iter().fold(0_u64, |acc, arr| {
        acc.saturating_add(arr.byte_count() as u64)
    });
    let lookup_table = Arc::new(StaticShortlistLookup::from_token_ids(
        vocabulary_size,
        token_ids,
    ));
    Ok((gpu_token_ids, lookup_table, resident_bytes))
}

/// Evaluates a narrowed `shortlist_head` alongside an uploaded
/// `[token_ids.len()]` uint32 ID table and packages it into a serving
/// [`GenericDraftVocabulary`].
#[cfg(feature = "direct-mlx")]
pub fn build_evaluated_generic_draft_vocabulary<
    Head: crate::layers::hybrid_weights::HybridProjectionHandle,
>(
    runtime: &MlxRuntime,
    shortlist_head: Head,
    token_ids: Vec<u32>,
    vocabulary_size: usize,
) -> Result<GenericDraftVocabulary<Head>, MlxRuntimeError> {
    let (gpu_token_ids, lookup_table, resident_bytes) = {
        let mut head_arrays = Vec::new();
        shortlist_head.append_array_references(&mut head_arrays);
        evaluate_shortlist_head_and_lookup(runtime, &token_ids, vocabulary_size, &head_arrays)?
    };
    Ok(GenericDraftVocabulary {
        shortlist_head,
        gpu_token_ids,
        lookup_table,
        selected_token_ids: token_ids,
        resident_bytes,
        enabled_for_serving: true,
    })
}

/// Gathers `token_ids` from a native bound or register-ordered `output_head`
/// and optionally converts the narrowed head into register order.
#[cfg(feature = "direct-mlx")]
pub fn gather_native_draft_vocabulary(
    runtime: &MlxRuntime,
    output_head: &NativeAffineProjection,
    token_ids: Vec<u32>,
    vocabulary_size: usize,
    register_kernels: Option<&RowBatchedMatmulKernels>,
) -> Result<Option<NativeDraftVocabulary>, MlxRuntimeError> {
    validate_shortlist_token_ids(&token_ids, vocabulary_size)?;
    let signed_rows: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
    let Some(mut shortlist_head) =
        slice_native_projection_rows(runtime, output_head, &signed_rows)?
    else {
        return Ok(None);
    };
    if let Some(kernels) = register_kernels {
        convert_native_projection_to_register_order(
            runtime,
            kernels,
            &mut shortlist_head,
            "convert native draft shortlist head",
        )
        .map_err(|err| MlxRuntimeError::RuntimeOperation {
            operation: "convert native draft shortlist head",
            description: err.to_string(),
        })?;
    }
    build_evaluated_generic_draft_vocabulary(runtime, shortlist_head, token_ids, vocabulary_size)
        .map(Some)
}

/// Validates that `token_ids` is non-empty and within `0..vocabulary_size`.
#[cfg(feature = "direct-mlx")]
pub fn validate_shortlist_token_ids(
    token_ids: &[u32],
    vocabulary_size: usize,
) -> Result<(), MlxRuntimeError> {
    let out_of_range = token_ids.is_empty()
        || token_ids
            .iter()
            .any(|&id| (id as usize) >= vocabulary_size || id > i32::MAX as u32);
    if out_of_range {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "validate shortlist token ids",
            description: "shortlist token ids must be non-empty and within vocabulary".to_owned(),
        });
    }
    Ok(())
}

/// Gathers `signed_token_ids` rows from `OwnedAffineWeights`.
#[cfg(feature = "direct-mlx")]
pub fn gather_owned_affine_rows(
    runtime: &MlxRuntime,
    source_weights: &OwnedAffineWeights,
    signed_rows: &[i32],
) -> Result<OwnedAffineWeights, MlxRuntimeError> {
    let indices = runtime.array_from_i32(signed_rows, &[signed_rows.len() as i32])?;
    match source_weights {
        OwnedAffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits,
            quantization_group_size,
        } => Ok(OwnedAffineWeights::Quantized {
            packed_weight: runtime.take_axis(packed_weight, &indices, 0)?,
            quantization_scales: runtime.take_axis(quantization_scales, &indices, 0)?,
            quantization_biases: runtime.take_axis(quantization_biases, &indices, 0)?,
            quantization_bits: *quantization_bits,
            quantization_group_size: *quantization_group_size,
        }),
        OwnedAffineWeights::Unquantized { weight } => Ok(OwnedAffineWeights::Unquantized {
            weight: runtime.take_axis(weight, &indices, 0)?,
        }),
    }
}

/// Restores `signed_rows` from a `RegisterOrderedWeight` back into
/// `OwnedAffineWeights`.
#[cfg(feature = "direct-mlx")]
pub fn gather_register_ordered_rows_as_affine(
    runtime: &MlxRuntime,
    converted: &RegisterOrderedWeight,
    signed_rows: &[i32],
) -> Result<OwnedAffineWeights, MlxRuntimeError> {
    let unpacked = converted
        .restored_rows(runtime, signed_rows)
        .map_err(|err| MlxRuntimeError::RuntimeOperation {
            operation: "unpack register-ordered shortlist rows",
            description: err.to_string(),
        })?;
    Ok(OwnedAffineWeights::Quantized {
        packed_weight: unpacked.packed_weight,
        quantization_scales: unpacked.scales,
        quantization_biases: unpacked.biases,
        quantization_bits: converted.format.bits(),
        quantization_group_size: converted.format.group_size(),
    })
}

#[cfg(feature = "direct-mlx")]
fn slice_native_projection_rows(
    runtime: &MlxRuntime,
    projection: &NativeAffineProjection,
    signed_rows: &[i32],
) -> Result<Option<NativeAffineProjection>, MlxRuntimeError> {
    let sliced = match &projection.storage {
        NativeAffineProjectionStorage::Bound(bound) => {
            gather_owned_affine_rows(runtime, bound, signed_rows)?
        }
        NativeAffineProjectionStorage::RegisterOrdered(reg) => {
            gather_register_ordered_rows_as_affine(runtime, reg, signed_rows)?
        }
        NativeAffineProjectionStorage::FusedIntoParent => return Ok(None),
    };
    Ok(Some(NativeAffineProjection::named(
        NARROWED_HEAD_NAME,
        sliced,
    )))
}

/// Downcasts or initializes `device_memo_slot` for `Target::Rotation` and runs
/// two-tier shortlist scoring.
#[cfg(feature = "direct-mlx")]
pub fn score_shortlist_with_dynamic_ring<Target: DraftShortlistTarget>(
    target: &Target,
    request: ShortlistScoreRequest<'_>,
) -> Result<Option<SlotCandidates>, TextExecutionError> {
    let erased_memo = request
        .device_memo_slot
        .get_or_insert_with(|| Box::new(DynamicShortlistDeviceMemo::<Target::Rotation>::new()));
    let Some(memo) = erased_memo
        .as_any_mut()
        .downcast_mut::<DynamicShortlistDeviceMemo<Target::Rotation>>()
    else {
        return Ok(None);
    };
    score_shortlist_candidates(
        target,
        request.dynamic_shortlist,
        memo,
        request.hidden_rows,
        request.candidate_count,
    )
    .map(Some)
}

/// Implements `install_draft_vocabulary`, `static_shortlist_lookup`, and
/// `score_draft_shortlist` for a native unrotated hybrid model owning
/// `draft_vocabulary: Option<NativeDraftVocabulary>`.
#[macro_export]
macro_rules! impl_native_hybrid_shortlist {
    (
        target_struct = $target_ident:ident,
        model = $model_ty:ty,
        unseated_expert_bytes = |$self_unseated:ident| $unseated_expr:expr
    ) => {
        $crate::define_hybrid_shortlist_target!(
            struct = $target_ident,
            model = $model_ty,
            rotation = (),
            apply_rotation = |_this, _rot, hidden_rows| { Ok(hidden_rows.retain()?) },
            dequantize = |this, signed_ids, activation_dtype| {
                let Some(rows_res) = this.model.weights.output_head.dequantized_rows(
                    &this.model.runtime,
                    signed_ids,
                    "restore MLX affine rows from register-ordered projection",
                ) else {
                    return Ok(None);
                };
                Ok(Some(
                    $crate::speculative::shortlist_candidates::match_dtype_and_transpose_dynamic_rows(
                        &this.model.runtime,
                        rows_res?,
                        activation_dtype,
                        Some(()),
                    )?,
                ))
            }
        );

        impl $model_ty {
            pub fn install_draft_vocabulary(
                &mut self,
                tokenizer_json_bytes: Option<&[u8]>,
                active_memory_limit_bytes: usize,
                uses_register_ordered_kernels: bool,
            ) -> Result<(), $crate::execution_error::TextExecutionError> {
                let vocab_size = self.config.vocabulary_size() as usize;
                let unseated_bytes = {
                    let $self_unseated = &*self;
                    $unseated_expr
                };
                let Some(token_ids) =
                    $crate::speculative::draft_vocabulary::resolve_model_shortlist_token_ids(
                        &self.runtime,
                        tokenizer_json_bytes,
                        vocab_size,
                        active_memory_limit_bytes,
                        unseated_bytes,
                    )
                else {
                    return Ok(());
                };
                let reg_kernels = uses_register_ordered_kernels
                    .then_some(self.kernels.register_ordered_kernels.as_ref())
                    .flatten();
                self.draft_vocabulary =
                    $crate::speculative::draft_vocabulary::gather_native_draft_vocabulary(
                        &self.runtime,
                        &self.weights.output_head,
                        token_ids,
                        vocab_size,
                        reg_kernels,
                    )?;
                Ok(())
            }

            #[must_use]
            pub fn static_shortlist_lookup(
                &self,
            ) -> Option<
                std::sync::Arc<
                    engine_core::speculative_decoding::dflash_drafter::StaticShortlistLookup,
                >,
            > {
                self.draft_vocabulary
                    .as_ref()
                    .filter(|vocab| vocab.enabled_for_serving)
                    .map(|vocab| std::sync::Arc::clone(&vocab.lookup_table))
            }

            pub fn score_draft_shortlist(
                &self,
                dynamic_shortlist: Option<
                    &engine_core::speculative_decoding::dflash_drafter::DynamicContextShortlist,
                >,
                device_memo_slot: &mut Option<
                    Box<dyn $crate::speculative::draft_round_target::DraftShortlistDeviceState>,
                >,
                hidden_rows: &mlx_bridge::MlxArray,
                candidate_count: i32,
            ) -> Result<
                Option<engine_core::speculative_decoding::dflash_drafter::SlotCandidates>,
                $crate::execution_error::TextExecutionError,
            > {
                let Some(vocab) = self
                    .draft_vocabulary
                    .as_ref()
                    .filter(|vocab| vocab.enabled_for_serving)
                else {
                    return Ok(None);
                };
                let project_fn =
                    |rows: &mlx_bridge::MlxArray| self.project(rows, &vocab.shortlist_head);
                let target = $target_ident {
                    model: self,
                    static_token_ids: &vocab.gpu_token_ids,
                    static_head_logits: &project_fn,
                };
                $crate::speculative::draft_vocabulary::score_shortlist_with_dynamic_ring(
                    &target,
                    $crate::speculative::draft_round_target::ShortlistScoreRequest {
                        dynamic_shortlist,
                        device_memo_slot,
                        hidden_rows,
                        candidate_count,
                    },
                )
            }
        }
    };
}

#[cfg(test)]
#[path = "draft_vocabulary_tests.rs"]
mod draft_vocabulary_tests;
