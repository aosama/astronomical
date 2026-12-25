//! Chunk bucket ownership, parallel lazy loading, zero-copy IOSurface aliasing,
//! visual-token column splicing, and `MLState` tier-promotion helpers for
//! [`super::stateful_decoder_stack::StatefulDecoderStack`].

use std::path::PathBuf;

use super::context_tier_plan::ContextTierLayout;
use super::run_error::DecoderRunError;
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlState};
use crate::documents::decoder_layer::causal_attention::CONTEXT_MASK_NAME;
use crate::documents::decoder_layer::deltanet_commit::{
    DeltaNetCommitScratch, DeltaNetLayerCommitNames,
};
use crate::documents::decoder_layer::deltanet_layer::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use crate::documents::decoder_layer::layer_shape::DeltaNetMixerShape;
use crate::documents::decoder_layer::stateful_decoder::{
    ARCHIVE_BANK_MASK_NAME, ARCHIVE_KEY_VALUE_STATE_PREFIX, DecoderLayerKind,
    KEY_VALUE_STATE_PREFIX, archive_kv_bank_location,
};
use crate::documents::vocabulary_head::FINAL_HIDDEN_STATES_NAME;
use crate::graph_interface::GraphInterface;

/// Deferred descriptor for loading a chunk `(tier_slots, token_count)` bucket
/// on first use.
#[derive(Clone, Debug)]
pub struct LazyChunkBucketSpec {
    pub chunk_path: PathBuf,
    pub function_name: String,
    pub interface: GraphInterface,
    pub compute_units: CoreMlComputeUnits,
}

/// One `(tier_slots, token_count)` function in a chunk's multifunction
/// package, either already loaded or deferred until first use.
pub struct StatefulChunkBucket {
    pub tier_slots: usize,
    pub token_count: usize,
    pub(super) program: Option<CoreMlGraphProgram>,
    pub(super) lazy_spec: Option<LazyChunkBucketSpec>,
    /// Leading active slots `[0..n)` already mirrored into this bucket's
    /// `context_mask` IOSurface, allowing `W = 1` decode to patch 1 row (2 B)
    /// instead of copying all `bank_slots` rows every step (`#3000`).
    pub(super) synced_context_mask_active_slots: Option<usize>,
    /// Populated archive bank count already mirrored into `archive_bank_mask`.
    pub(super) synced_archive_bank_count: Option<usize>,
}

impl StatefulChunkBucket {
    #[must_use]
    pub fn loaded_for_tier(
        tier_slots: usize,
        token_count: usize,
        program: CoreMlGraphProgram,
    ) -> Self {
        Self {
            tier_slots,
            token_count,
            program: Some(program),
            lazy_spec: None,
            synced_context_mask_active_slots: None,
            synced_archive_bank_count: None,
        }
    }

    #[must_use]
    pub fn lazy_for_tier(tier_slots: usize, token_count: usize, spec: LazyChunkBucketSpec) -> Self {
        Self {
            tier_slots,
            token_count,
            program: None,
            lazy_spec: Some(spec),
            synced_context_mask_active_slots: None,
            synced_archive_bank_count: None,
        }
    }

    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.program.is_some()
    }

    pub(super) fn program(&self) -> Result<&CoreMlGraphProgram, DecoderRunError> {
        self.program
            .as_ref()
            .ok_or(DecoderRunError::MissingTierBucket {
                tier_slots: self.tier_slots,
                token_count: self.token_count,
            })
    }

    pub(super) fn program_mut(&mut self) -> Result<&mut CoreMlGraphProgram, DecoderRunError> {
        let tier_slots = self.tier_slots;
        let token_count = self.token_count;
        self.program
            .as_mut()
            .ok_or(DecoderRunError::MissingTierBucket {
                tier_slots,
                token_count,
            })
    }
}

/// One stacked chunk of decoder layers sharing a single persistent `MLState`
/// sized for `state_tier_slots` and dynamically promoted when context grows.
pub struct StatefulChunk {
    pub(super) buckets: Vec<StatefulChunkBucket>,
    pub(super) verify_buckets: Vec<StatefulChunkBucket>,
    pub(super) layer_kinds: Vec<DecoderLayerKind>,
    pub(super) deltanet_commit_names: Vec<DeltaNetLayerCommitNames>,
    pub(super) deltanet_shape: Option<DeltaNetMixerShape>,
    pub(super) commit_scratch: Option<DeltaNetCommitScratch>,
    pub(super) draft_tap_count: usize,
    pub(super) state: CoreMlState,
    pub(super) state_tier_slots: usize,
    pub(super) attention_layer_indices: Vec<usize>,
    pub(super) has_attention: bool,
}

impl StatefulChunk {
    /// Wraps `buckets` (one per `(tier_slots, token_count)` pair) and allocates
    /// the initial minimal [`CoreMlState`] from the eagerly loaded base-tier
    /// single-token (`reply_1`) bucket.
    pub fn new(
        mut buckets: Vec<StatefulChunkBucket>,
        base_tier_slots: usize,
    ) -> Result<Self, DecoderRunError> {
        if buckets.is_empty() {
            return Err(DecoderRunError::MissingSingleTokenFunction);
        }
        buckets.sort_by_key(|bucket| (bucket.tier_slots, std::cmp::Reverse(bucket.token_count)));
        let Some(reply_bucket) = buckets
            .iter()
            .find(|bucket| bucket.tier_slots == base_tier_slots && bucket.token_count == 1)
        else {
            return Err(DecoderRunError::MissingSingleTokenFunction);
        };
        let reply_program = reply_bucket
            .program()
            .map_err(|_| DecoderRunError::MissingSingleTokenFunction)?;
        let state = reply_program.new_state()?;
        let attention_layer_indices = extract_attention_layer_indices(reply_program.interface());
        let has_attention = !attention_layer_indices.is_empty();
        Ok(Self {
            buckets,
            verify_buckets: Vec::new(),
            layer_kinds: Vec::new(),
            deltanet_commit_names: Vec::new(),
            deltanet_shape: None,
            commit_scratch: None,
            draft_tap_count: 0,
            state,
            state_tier_slots: base_tier_slots,
            attention_layer_indices,
            has_attention,
        })
    }

    /// Attaches deferred `verify_<W>` tier buckets, DeltaNet rollback metadata,
    /// and tapped-layer count for pure-ANE DFlash2 speculative decoding.
    #[must_use]
    pub fn with_speculative_verify_support(
        mut self,
        mut verify_buckets: Vec<StatefulChunkBucket>,
        layer_kinds: Vec<DecoderLayerKind>,
        deltanet_shape: Option<DeltaNetMixerShape>,
        verify_width: usize,
        draft_tap_count: usize,
    ) -> Self {
        verify_buckets.sort_by_key(|bucket| bucket.tier_slots);
        self.commit_scratch =
            deltanet_shape.map(|shape| DeltaNetCommitScratch::new(shape, verify_width));
        self.deltanet_commit_names = DeltaNetLayerCommitNames::for_chunk_layers(&layer_kinds);
        self.verify_buckets = verify_buckets;
        self.layer_kinds = layer_kinds;
        self.deltanet_shape = deltanet_shape;
        self.draft_tap_count = draft_tap_count;
        self
    }

    #[must_use]
    pub fn verify_bucket_index_for_tier(
        &self,
        tier_slots: usize,
        verify_width: usize,
    ) -> Option<usize> {
        for (bucket_index, bucket) in self.verify_buckets.iter().enumerate() {
            if bucket.tier_slots == tier_slots && bucket.token_count == verify_width {
                return Some(bucket_index);
            }
        }
        None
    }

    #[must_use]
    pub fn draft_tap_count(&self) -> usize {
        self.draft_tap_count
    }

    #[must_use]
    pub fn bucket_keys(&self) -> Vec<(usize, usize)> {
        let mut keys = Vec::with_capacity(self.buckets.len());
        for bucket in &self.buckets {
            keys.push((bucket.tier_slots, bucket.token_count));
        }
        keys
    }

    #[must_use]
    pub fn widths_for_tier(&self, tier_slots: usize) -> Vec<usize> {
        let mut widths = Vec::new();
        for bucket in &self.buckets {
            if bucket.tier_slots == tier_slots {
                widths.push(bucket.token_count);
            }
        }
        widths
    }

    #[must_use]
    pub fn bucket_index_for_tier(&self, tier_slots: usize, token_count: usize) -> Option<usize> {
        for (bucket_index, bucket) in self.buckets.iter().enumerate() {
            if bucket.tier_slots == tier_slots && bucket.token_count == token_count {
                return Some(bucket_index);
            }
        }
        None
    }
}

/// Row-major fp16 visual embeddings spliced into `<|image_pad|>` columns of
/// the first decoder chunk's input surface during prompt prefill.
pub struct VisualTokenSplice<'a> {
    pub image_pad_token_id: u32,
    pub visual_embeddings_fp16: &'a [u16],
    pub consumed_visual_tokens: usize,
}

/// Clears tracked mask sync state across every chunk bucket after any reset,
/// bank rollover, or state restore so the next step writes full masks.
pub(super) fn invalidate_all_bucket_mask_syncs(chunks: &mut [StatefulChunk]) {
    for chunk in chunks {
        for bucket in &mut chunk.buckets {
            bucket.synced_context_mask_active_slots = None;
            bucket.synced_archive_bank_count = None;
        }
        for bucket in &mut chunk.verify_buckets {
            bucket.synced_context_mask_active_slots = None;
            bucket.synced_archive_bank_count = None;
        }
    }
}

/// Syncs `context_mask` (incrementally patching only newly filled rows when
/// possible) and `archive_bank_mask` (only when `filled_archive_banks` changes)
/// into `bucket`'s input IOSurfaces (`#3000`).
pub(super) fn sync_bucket_attention_masks(
    bucket: &mut StatefulChunkBucket,
    active_slot: usize,
    context_mask_fp16: &[u16],
    filled_archive_banks: usize,
    active_archive_mask: &[u16],
) -> Result<(), DecoderRunError> {
    match bucket.synced_context_mask_active_slots {
        Some(synced_slots) if synced_slots == active_slot => {}
        Some(synced_slots) if synced_slots < active_slot => {
            let patch_count = active_slot - synced_slots;
            bucket.program_mut()?.write_input_rows(
                CONTEXT_MASK_NAME,
                synced_slots,
                patch_count,
                &context_mask_fp16[synced_slots..active_slot],
            )?;
            bucket.synced_context_mask_active_slots = Some(active_slot);
        }
        _ => {
            bucket
                .program_mut()?
                .write_input(CONTEXT_MASK_NAME, context_mask_fp16)?;
            bucket.synced_context_mask_active_slots = Some(active_slot);
        }
    }
    if !active_archive_mask.is_empty()
        && bucket.synced_archive_bank_count != Some(filled_archive_banks)
    {
        bucket
            .program_mut()?
            .write_input(ARCHIVE_BANK_MASK_NAME, active_archive_mask)?;
        bucket.synced_archive_bank_count = Some(filled_archive_banks);
    }
    Ok(())
}

/// Loads one deferred chunk bucket program from its descriptor.
pub fn load_lazy_chunk_bucket_spec(
    spec: &LazyChunkBucketSpec,
) -> Result<CoreMlGraphProgram, DecoderRunError> {
    Ok(CoreMlGraphProgram::load_function(
        &spec.chunk_path,
        Some(&spec.function_name),
        spec.interface.clone(),
        spec.compute_units,
    )?)
}

/// Installs pre-compiled programs into `bucket_index` across all `chunks`
/// (either regular `buckets` or speculative `verify_buckets`) and binds
/// zero-copy inter-chunk IOSurface aliases.
pub(super) fn install_loaded_chunk_bucket_programs(
    chunks: &mut [StatefulChunk],
    bucket_index: usize,
    is_verify: bool,
    loaded_programs: Vec<CoreMlGraphProgram>,
) -> Result<(), DecoderRunError> {
    if loaded_programs.len() != chunks.len() {
        return Err(DecoderRunError::BucketInstallChunkCountMismatch {
            expected_chunks: chunks.len(),
            actual_programs: loaded_programs.len(),
        });
    }
    for (chunk, program) in chunks.iter_mut().zip(loaded_programs) {
        let bucket = if is_verify {
            &mut chunk.verify_buckets[bucket_index]
        } else {
            &mut chunk.buckets[bucket_index]
        };
        bucket.program = Some(program);
        bucket.synced_context_mask_active_slots = None;
        bucket.synced_archive_bank_count = None;
    }
    for chunk_index in 1..chunks.len() {
        let (left, right) = chunks.split_at_mut(chunk_index);
        let producer = if is_verify {
            left[chunk_index - 1].verify_buckets[bucket_index].program()?
        } else {
            left[chunk_index - 1].buckets[bucket_index].program()?
        };
        let consumer = if is_verify {
            right[0].verify_buckets[bucket_index].program_mut()?
        } else {
            right[0].buckets[bucket_index].program_mut()?
        };
        consumer.alias_input_to_output(HIDDEN_STATES_NAME, producer, LAYER_OUTPUTS_NAME)?;
    }
    Ok(())
}

pub(super) fn collect_active_and_populated_state_names(
    chunk: &StatefulChunk,
    populated_archive_banks: usize,
    state_archive_capacity: usize,
    bank_slots: usize,
) -> Vec<String> {
    let archive_prefix = format!("{ARCHIVE_KEY_VALUE_STATE_PREFIX}_");
    let mut names = Vec::new();
    for spec in chunk.state.states() {
        if !spec.name().starts_with(&archive_prefix) {
            names.push(spec.name().to_owned());
        }
    }
    let banks_to_clear = populated_archive_banks.min(state_archive_capacity);
    for &layer_index in &chunk.attention_layer_indices {
        for bank_index in 0..banks_to_clear {
            let (archive_name, _) = archive_kv_bank_location(
                layer_index,
                bank_index,
                state_archive_capacity,
                bank_slots,
            );
            if !names.contains(&archive_name) {
                names.push(archive_name);
            }
        }
    }
    names
}

pub(super) fn copy_live_state_to_promoted_tier(
    chunk: &StatefulChunk,
    promoted_state: &mut CoreMlState,
    populated_archive_banks: usize,
    old_archive_capacity: usize,
    new_archive_capacity: usize,
    bank_slots: usize,
) -> Result<(), DecoderRunError> {
    let archive_prefix = format!("{ARCHIVE_KEY_VALUE_STATE_PREFIX}_");
    for spec in chunk.state.states() {
        if !spec.name().starts_with(&archive_prefix) {
            promoted_state.copy_rows_from(
                &chunk.state,
                spec.name(),
                0,
                spec.name(),
                0,
                spec.channel_count(),
            )?;
        }
    }
    for &layer_index in &chunk.attention_layer_indices {
        for bank_index in 0..populated_archive_banks {
            let (src_name, src_offset) =
                archive_kv_bank_location(layer_index, bank_index, old_archive_capacity, bank_slots);
            let (dst_name, dst_offset) =
                archive_kv_bank_location(layer_index, bank_index, new_archive_capacity, bank_slots);
            promoted_state.copy_rows_from(
                &chunk.state,
                &src_name,
                src_offset,
                &dst_name,
                dst_offset,
                bank_slots,
            )?;
        }
    }
    Ok(())
}

pub(super) fn validate_chunk_tiers_and_widths(
    chunks: &[StatefulChunk],
    tier_layout: &ContextTierLayout,
) -> Result<Vec<usize>, DecoderRunError> {
    let Some(first_chunk) = chunks.first() else {
        return Err(DecoderRunError::EmptyChunkStack);
    };
    let expected_widths = first_chunk.widths_for_tier(tier_layout.base_tier_slots());
    if !expected_widths.contains(&1) {
        return Err(DecoderRunError::MissingSingleTokenFunction);
    }
    for &tier_slots in tier_layout.tiers_ascending() {
        let tier_widths = first_chunk.widths_for_tier(tier_slots);
        if tier_widths != expected_widths {
            return Err(DecoderRunError::MismatchedChunkWidths {
                chunk_index: 0,
                expected_widths,
                actual_widths: tier_widths,
            });
        }
    }
    let expected_keys = first_chunk.bucket_keys();
    for (chunk_index, chunk) in chunks.iter().enumerate().skip(1) {
        if chunk.bucket_keys() != expected_keys {
            return Err(DecoderRunError::MismatchedChunkWidths {
                chunk_index,
                expected_widths,
                actual_widths: chunk.widths_for_tier(tier_layout.base_tier_slots()),
            });
        }
    }
    Ok(expected_widths)
}

pub(super) fn is_bucket_loaded_across_chunks(
    chunks: &[StatefulChunk],
    bucket_index: usize,
) -> bool {
    chunks
        .iter()
        .all(|chunk| chunk.buckets[bucket_index].is_loaded())
}

pub(super) fn resident_widths_descending_for_tier(
    chunks: &[StatefulChunk],
    tier_slots: usize,
) -> Vec<usize> {
    let Some(first_chunk) = chunks.first() else {
        return Vec::new();
    };
    first_chunk
        .buckets
        .iter()
        .enumerate()
        .filter(|(bucket_index, bucket)| {
            bucket.tier_slots == tier_slots && is_bucket_loaded_across_chunks(chunks, *bucket_index)
        })
        .map(|(_, bucket)| bucket.token_count)
        .collect()
}

pub(super) fn has_resident_multi_token_bucket_for_tier(
    chunks: &[StatefulChunk],
    tier_slots: usize,
) -> bool {
    let Some(first_chunk) = chunks.first() else {
        return false;
    };
    first_chunk
        .buckets
        .iter()
        .enumerate()
        .any(|(bucket_index, bucket)| {
            bucket.tier_slots == tier_slots
                && bucket.token_count > 1
                && is_bucket_loaded_across_chunks(chunks, bucket_index)
        })
}

pub(super) fn collect_lazy_bucket_specs(
    chunks: &[StatefulChunk],
    bucket_index: usize,
) -> Result<Vec<LazyChunkBucketSpec>, DecoderRunError> {
    let mut specs = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let bucket = &chunk.buckets[bucket_index];
        let spec = bucket
            .lazy_spec
            .clone()
            .ok_or(DecoderRunError::MissingTierBucket {
                tier_slots: bucket.tier_slots,
                token_count: bucket.token_count,
            })?;
        specs.push(spec);
    }
    Ok(specs)
}

pub(super) fn load_bucket_specs_in_parallel(
    specs: &[LazyChunkBucketSpec],
) -> Result<Vec<CoreMlGraphProgram>, DecoderRunError> {
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(specs.len());
        for spec in specs {
            handles.push(scope.spawn(move || load_lazy_chunk_bucket_spec(spec)));
        }
        let mut loaded = Vec::with_capacity(handles.len());
        for handle in handles {
            let program = handle
                .join()
                .expect("lazy chunk bucket loader thread panicked")?;
            loaded.push(program);
        }
        Ok(loaded)
    })
}

pub(super) fn alias_chunk_surfaces_for_bucket(
    chunks: &mut [StatefulChunk],
    bucket_index: usize,
) -> Result<(), DecoderRunError> {
    for chunk_index in 1..chunks.len() {
        let (earlier, later) = chunks.split_at_mut(chunk_index);
        let producer_program = earlier[chunk_index - 1].buckets[bucket_index].program()?;
        let consumer_program = later[0].buckets[bucket_index].program_mut()?;
        consumer_program.alias_input_to_output(
            HIDDEN_STATES_NAME,
            producer_program,
            LAYER_OUTPUTS_NAME,
        )?;
    }
    Ok(())
}

pub(super) fn alias_chunk_surfaces(
    chunks: &mut [StatefulChunk],
    output_head: &mut CoreMlGraphProgram,
    base_tier_slots: usize,
) -> Result<(), DecoderRunError> {
    let bucket_count = chunks[0].buckets.len();
    for bucket_index in 0..bucket_count {
        if is_bucket_loaded_across_chunks(chunks, bucket_index) {
            alias_chunk_surfaces_for_bucket(chunks, bucket_index)?;
        }
    }
    let last_chunk = &chunks[chunks.len() - 1];
    let reply_bucket_index = last_chunk
        .bucket_index_for_tier(base_tier_slots, 1)
        .ok_or(DecoderRunError::MissingSingleTokenFunction)?;
    let last_reply_program = last_chunk.buckets[reply_bucket_index].program()?;
    output_head.alias_input_to_output(
        FINAL_HIDDEN_STATES_NAME,
        last_reply_program,
        LAYER_OUTPUTS_NAME,
    )?;
    Ok(())
}

pub(super) fn overwrite_visual_columns(
    step_tokens: &[u32],
    hidden_channels: usize,
    channel_major_scratch: &mut [u16],
    splice: &mut VisualTokenSplice<'_>,
) -> Result<(), DecoderRunError> {
    let step_width = step_tokens.len();
    let available_tokens = splice.visual_embeddings_fp16.len() / hidden_channels;
    for (column_index, &token_id) in step_tokens.iter().enumerate() {
        if token_id != splice.image_pad_token_id {
            continue;
        }
        if splice.consumed_visual_tokens >= available_tokens {
            return Err(DecoderRunError::VisualEmbeddingCountMismatch {
                consumed: splice.consumed_visual_tokens + 1,
                available: available_tokens,
            });
        }
        let row_start = splice.consumed_visual_tokens * hidden_channels;
        let visual_row = &splice.visual_embeddings_fp16[row_start..row_start + hidden_channels];
        for (channel_index, &half_bits) in visual_row.iter().enumerate() {
            channel_major_scratch[channel_index * step_width + column_index] = half_bits;
        }
        splice.consumed_visual_tokens += 1;
    }
    Ok(())
}

fn extract_attention_layer_indices(interface: &GraphInterface) -> Vec<usize> {
    let prefix = format!("{KEY_VALUE_STATE_PREFIX}_");
    let mut indices = Vec::new();
    for state in interface.states() {
        if let Some(suffix) = state.name().strip_prefix(&prefix)
            && let Ok(layer_index) = suffix.parse::<usize>()
        {
            indices.push(layer_index);
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}
