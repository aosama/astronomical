//! Two-tier static + dynamic shortlist output head for Inkling-2 DFlash2
//! drafting.
//!
//! Prefers a drafter-shipped curated hot vocabulary (`hot_vocab_64k_v2.json`
//! or `hot_vocab.json`, e.g. Temet's 65,536-token list) and falls back to
//! `text_generation::speculative::draft_vocabulary`'s tokenizer-derived
//! shortlist. Unlisted prompt/reply tokens stay active via the per-session
//! dynamic context FIFO ring (`score_shortlist_with_dynamic_ring`), cutting
//! drafter `lm_head` bandwidth by ~3× without losing rare-token recall.

use std::path::Path;
use std::sync::Arc;

use engine_core::speculative_decoding::dflash_drafter::{SlotCandidates, StaticShortlistLookup};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;
use text_generation::speculative::draft_round_target::ShortlistScoreRequest;
use text_generation::speculative::draft_vocabulary::{
    evaluate_shortlist_head_and_lookup, load_drafter_hot_vocab_token_ids,
    resolve_model_shortlist_token_ids, score_shortlist_with_dynamic_ring,
    validate_shortlist_token_ids,
};
use text_generation::speculative::shortlist_candidates::{
    DraftShortlistTarget, DynamicHeadRowsResult, match_dtype_and_transpose_dynamic_rows,
};

use crate::network::AffineProjection;

/// Narrowed affine output head holding only the high-frequency shortlist rows.
pub(super) struct Inkling2DraftVocabulary {
    shortlist_head: AffineProjection,
    gpu_token_ids: MlxArray,
    lookup_table: Arc<StaticShortlistLookup>,
    token_count: usize,
    resident_bytes: u64,
}

impl Inkling2DraftVocabulary {
    /// Builds an evaluated shortlist head from a drafter's `hot_vocab*.json`
    /// (preferred) or the model directory's `tokenizer.json` (fallback).
    pub(super) fn install_for_drafter(
        runtime: &MlxRuntime,
        full_output_head: &AffineProjection,
        scored_vocabulary_size: usize,
        target_model_directory: &Path,
        drafter_directory: &Path,
        active_memory_limit_bytes: usize,
        unseated_expert_bytes: u64,
    ) -> Result<Option<Self>, MlxRuntimeError> {
        let token_ids = load_drafter_hot_vocab_token_ids(drafter_directory, scored_vocabulary_size)
            .or_else(|| {
                let tokenizer_bytes =
                    std::fs::read(target_model_directory.join("tokenizer.json")).ok();
                resolve_model_shortlist_token_ids(
                    runtime,
                    tokenizer_bytes.as_deref(),
                    scored_vocabulary_size,
                    active_memory_limit_bytes,
                    unseated_expert_bytes,
                )
            });
        let Some(token_ids) = token_ids else {
            return Ok(None);
        };
        validate_shortlist_token_ids(&token_ids, scored_vocabulary_size)?;
        let signed_rows: Vec<i32> = token_ids.iter().map(|&token_id| token_id as i32).collect();
        let shortlist_head = full_output_head.slice_rows(runtime, &signed_rows)?;
        let mut head_arrays = Vec::with_capacity(3);
        shortlist_head.append_array_references(&mut head_arrays);
        let (gpu_token_ids, lookup_table, resident_bytes) = evaluate_shortlist_head_and_lookup(
            runtime,
            &token_ids,
            scored_vocabulary_size,
            &head_arrays,
        )?;
        Ok(Some(Self {
            shortlist_head,
            gpu_token_ids,
            lookup_table,
            token_count: token_ids.len(),
            resident_bytes,
        }))
    }

    #[must_use]
    pub(super) fn static_lookup(&self) -> Arc<StaticShortlistLookup> {
        Arc::clone(&self.lookup_table)
    }

    #[must_use]
    pub(super) fn token_count(&self) -> usize {
        self.token_count
    }

    #[must_use]
    pub(super) fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub(super) fn score_candidates(
        &self,
        runtime: &MlxRuntime,
        full_output_head: &AffineProjection,
        request: ShortlistScoreRequest<'_>,
    ) -> Result<Option<SlotCandidates>, TextExecutionError> {
        let target = Inkling2ShortlistTarget {
            runtime,
            shortlist_head: &self.shortlist_head,
            full_output_head,
            static_token_ids: &self.gpu_token_ids,
        };
        score_shortlist_with_dynamic_ring(&target, request)
    }
}

struct Inkling2ShortlistTarget<'model> {
    runtime: &'model MlxRuntime,
    shortlist_head: &'model AffineProjection,
    full_output_head: &'model AffineProjection,
    static_token_ids: &'model MlxArray,
}

impl DraftShortlistTarget for Inkling2ShortlistTarget<'_> {
    type Rotation = ();

    fn runtime(&self) -> &MlxRuntime {
        self.runtime
    }

    fn static_token_ids(&self) -> &MlxArray {
        self.static_token_ids
    }

    fn static_shortlist_logits(
        &self,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        // Keep logits in the activation dtype (bfloat16) so the fused shortlist
        // top-K Metal pass reads half the memory before widening to float32.
        Ok(self.shortlist_head.project(self.runtime, hidden_rows)?)
    }

    fn dequantized_transposed_head_rows(
        &self,
        token_ids: &[i32],
        target_dtype: MlxDtype,
    ) -> DynamicHeadRowsResult<Self::Rotation> {
        let row_indices = self
            .runtime
            .array_from_i32(token_ids, &[token_ids.len() as i32])?;
        let unpacked = self
            .full_output_head
            .unpacked_rows(self.runtime, &row_indices)?;
        let transposed =
            match_dtype_and_transpose_dynamic_rows(self.runtime, unpacked, target_dtype, Some(()))?;
        Ok(Some(transposed))
    }
}
