//! Stateful multifunction Neural Engine decoder runner with zero-copy
//! IOSurface chaining between chunks and into the vocabulary output head.
//!
//! Each chunk holds one shared [`CoreMlState`] and a set of width-specialized
//! functions (`prompt_128`, `prompt_64`, `prompt_16`, `reply_1`). Adjacent
//! chunks alias `layer_outputs` directly onto the next chunk's `hidden_states`,
//! and the final chunk's `reply_1` aliases directly onto the vocabulary head's
//! `final_hidden_states`, eliminating host memory copies across the stack.

use std::path::PathBuf;

use super::locked_surface_sampling::{SamplingParameters, sample_from_output_head};
use super::packed_ternary_lexicon::PackedTernaryLexicon;
use super::run_error::DecoderRunError;
use super::token_sampling::SeededDraws;
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, CoreMlState};
use crate::documents::decoder_layer::attention_layer::{ROTARY_COSINES_NAME, ROTARY_SINES_NAME};
use crate::documents::decoder_layer::causal_attention::{CONTEXT_MASK_NAME, MASKED_SCORE};
use crate::documents::decoder_layer::deltanet_layer::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use crate::documents::decoder_layer::rotary_position::rotary_tables;
use crate::documents::decoder_layer::stateful_decoder::SLOT_START_NAME;
use crate::documents::vocabulary_head::{FINAL_HIDDEN_STATES_NAME, logits_slice_name};
use crate::graph_interface::GraphInterface;
use crate::weights::half_precision::{
    f16_bits_slice_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits,
};

/// Shape and rotary parameters shared across every chunk in a stateful stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatefulStackConfig {
    pub hidden_channels: usize,
    pub lexicon_slice_count: usize,
    pub context_slots: usize,
    pub rotary_pair_count: usize,
    pub rotary_base: f32,
}

/// Deferred descriptor for loading a multi-token prefill bucket on first use.
#[derive(Clone, Debug)]
pub struct LazyChunkBucketSpec {
    pub chunk_path: PathBuf,
    pub function_name: String,
    pub interface: GraphInterface,
    pub compute_units: CoreMlComputeUnits,
}

/// One width-specialized function in a chunk's multifunction package, either
/// already loaded (`reply_1`) or deferred until first use (`prompt_128`, ...).
pub struct StatefulChunkBucket {
    pub token_count: usize,
    program: Option<CoreMlGraphProgram>,
    lazy_spec: Option<LazyChunkBucketSpec>,
}

impl StatefulChunkBucket {
    #[must_use]
    pub fn loaded(token_count: usize, program: CoreMlGraphProgram) -> Self {
        Self {
            token_count,
            program: Some(program),
            lazy_spec: None,
        }
    }

    #[must_use]
    pub fn lazy(token_count: usize, spec: LazyChunkBucketSpec) -> Self {
        Self {
            token_count,
            program: None,
            lazy_spec: Some(spec),
        }
    }

    #[must_use]
    pub fn is_loaded(&self) -> bool {
        self.program.is_some()
    }

    fn program(&self) -> Result<&CoreMlGraphProgram, DecoderRunError> {
        self.program
            .as_ref()
            .ok_or(DecoderRunError::MissingSingleTokenFunction)
    }

    fn program_mut(&mut self) -> Result<&mut CoreMlGraphProgram, DecoderRunError> {
        self.program
            .as_mut()
            .ok_or(DecoderRunError::MissingSingleTokenFunction)
    }
}

/// One stacked chunk of decoder layers sharing a single persistent `MLState`.
pub struct StatefulChunk {
    buckets: Vec<StatefulChunkBucket>,
    state: CoreMlState,
    has_attention: bool,
}

impl StatefulChunk {
    /// Wraps `buckets` (one per supported token width) and allocates their
    /// shared zero-initialized [`CoreMlState`] from the eagerly loaded
    /// single-token (`reply_1`) bucket.
    pub fn new(mut buckets: Vec<StatefulChunkBucket>) -> Result<Self, DecoderRunError> {
        if buckets.is_empty() {
            return Err(DecoderRunError::MissingSingleTokenFunction);
        }
        buckets.sort_by_key(|bucket| std::cmp::Reverse(bucket.token_count));
        let Some(reply_bucket) = buckets.iter().find(|bucket| bucket.token_count == 1) else {
            return Err(DecoderRunError::MissingSingleTokenFunction);
        };
        let reply_program = reply_bucket.program()?;
        let state = reply_program.new_state()?;
        let has_attention = reply_program
            .interface()
            .input_index(ROTARY_COSINES_NAME)
            .is_some();
        Ok(Self {
            buckets,
            state,
            has_attention,
        })
    }

    #[must_use]
    pub fn widths(&self) -> Vec<usize> {
        let mut widths = Vec::with_capacity(self.buckets.len());
        for bucket in &self.buckets {
            widths.push(bucket.token_count);
        }
        widths
    }

    #[must_use]
    pub fn bucket_index(&self, token_count: usize) -> Option<usize> {
        for (bucket_index, bucket) in self.buckets.iter().enumerate() {
            if bucket.token_count == token_count {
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

/// Pure Neural Engine autoregressive decoder runner: stacked stateful chunks
/// chained zero-copy into the vocabulary output head.
pub struct StatefulDecoderStack {
    chunks: Vec<StatefulChunk>,
    output_head: CoreMlGraphProgram,
    config: StatefulStackConfig,
    widths_descending: Vec<usize>,
    position: usize,
    context_mask_fp16: Vec<u16>,
    prompt_scratch_fp16: Vec<u16>,
    single_hidden_scratch_fp16: Vec<u16>,
}

impl StatefulDecoderStack {
    /// Validates chunk width consistency, binds zero-copy IOSurface aliases
    /// between adjacent chunks and from the final chunk into `output_head`,
    /// and pre-allocates reusable host scratch buffers.
    pub fn new(
        mut chunks: Vec<StatefulChunk>,
        mut output_head: CoreMlGraphProgram,
        config: StatefulStackConfig,
    ) -> Result<Self, DecoderRunError> {
        let widths_descending = validate_chunk_widths(&chunks)?;
        alias_chunk_surfaces(&mut chunks, &mut output_head)?;
        let max_width = widths_descending[0];
        let masked_bits = f32_to_f16_bits(MASKED_SCORE);
        Ok(Self {
            chunks,
            output_head,
            config,
            widths_descending,
            position: 0,
            context_mask_fp16: vec![masked_bits; config.context_slots],
            prompt_scratch_fp16: vec![0_u16; config.hidden_channels * max_width],
            single_hidden_scratch_fp16: vec![0_u16; config.hidden_channels],
        })
    }

    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    #[must_use]
    pub fn context_slots(&self) -> usize {
        self.config.context_slots
    }

    #[must_use]
    pub fn supported_widths(&self) -> &[usize] {
        &self.widths_descending
    }

    /// Zeroes every chunk's `MLState` and resets the context mask and position
    /// to 0 so the next conversation starts clean with zero reallocation.
    pub fn restart(&mut self) -> Result<(), DecoderRunError> {
        for chunk in &mut self.chunks {
            chunk.state.zero_all()?;
        }
        self.position = 0;
        self.context_mask_fp16.fill(f32_to_f16_bits(MASKED_SCORE));
        Ok(())
    }

    /// Runs `token_ids` through the decoder stack using the largest supported
    /// prompt buckets first (`128`, `64`, `16`, `1`), returning the token width
    /// of the final step so [`Self::predict_head_from_last_step`] knows where
    /// the last token's hidden state resides.
    pub fn ingest_prompt_tokens(
        &mut self,
        token_ids: &[u32],
        lexicon: &PackedTernaryLexicon,
    ) -> Result<usize, DecoderRunError> {
        self.ingest_prompt_tokens_with_visual_splice(token_ids, lexicon, None)
    }

    /// Runs `token_ids` through the decoder stack using the largest supported
    /// prompt buckets first, overwriting every `image_pad_token_id` column in
    /// `chunk_00`'s hidden-state input with the next row of `visual_splice`.
    pub fn ingest_prompt_tokens_with_visual_splice(
        &mut self,
        token_ids: &[u32],
        lexicon: &PackedTernaryLexicon,
        mut visual_splice: Option<&mut VisualTokenSplice<'_>>,
    ) -> Result<usize, DecoderRunError> {
        if token_ids.is_empty() {
            return Ok(0);
        }
        self.check_capacity(token_ids.len())?;
        let mut cursor = 0_usize;
        let mut last_width = 0_usize;
        while cursor < token_ids.len() {
            let remaining = token_ids.len() - cursor;
            let step_width = largest_fitting_width(&self.widths_descending, remaining);
            let element_count = self.config.hidden_channels * step_width;
            let step_tokens = &token_ids[cursor..cursor + step_width];
            lexicon.write_channel_major_meanings(
                step_tokens,
                &mut self.prompt_scratch_fp16[..element_count],
            )?;
            if let Some(splice) = visual_splice.as_deref_mut() {
                overwrite_visual_columns(
                    step_tokens,
                    self.config.hidden_channels,
                    &mut self.prompt_scratch_fp16[..element_count],
                    splice,
                )?;
            }
            self.run_width_step(step_width)?;
            cursor += step_width;
            last_width = step_width;
        }
        Ok(last_width)
    }

    /// Runs the vocabulary output head on the last token produced by
    /// [`Self::ingest_prompt_tokens`]. When `last_step_width == 1`, the final
    /// chunk's `reply_1` surface is already aliased into `output_head` with
    /// zero host copy; for wider buckets only the single final column (4 KB)
    /// is read from the locked output surface.
    pub fn predict_head_from_last_step(
        &mut self,
        last_step_width: usize,
    ) -> Result<(), DecoderRunError> {
        if last_step_width > 1 {
            let last_chunk = self.chunks.last().ok_or(DecoderRunError::EmptyChunkStack)?;
            let bucket_index = last_chunk
                .bucket_index(last_step_width)
                .ok_or(DecoderRunError::MissingSingleTokenFunction)?;
            let locked = last_chunk.buckets[bucket_index]
                .program()?
                .lock_output_surface(LAYER_OUTPUTS_NAME)?;
            locked.copy_column(last_step_width - 1, &mut self.single_hidden_scratch_fp16);
            drop(locked);
            self.output_head
                .write_input(FINAL_HIDDEN_STATES_NAME, &self.single_hidden_scratch_fp16)?;
        }
        self.output_head.predict()?;
        Ok(())
    }

    /// Samples one token directly from the locked output-head IOSurfaces after
    /// [`Self::predict_head_from_last_step`] or [`Self::step_decode_without_sampling`].
    pub fn sample_next_token(
        &self,
        sampling: SamplingParameters,
        draws: &mut SeededDraws,
    ) -> Result<u32, DecoderRunError> {
        sample_from_output_head(
            &self.output_head,
            self.config.lexicon_slice_count,
            0,
            sampling,
            draws,
        )
    }

    /// Runs one autoregressive decode token through every chunk and the output
    /// head via zero-copy aliased IOSurfaces, then samples the next token
    /// directly from locked output-head surfaces.
    pub fn step_decode_token(
        &mut self,
        token_id: u32,
        lexicon: &PackedTernaryLexicon,
        sampling: SamplingParameters,
        draws: &mut SeededDraws,
    ) -> Result<u32, DecoderRunError> {
        self.step_decode_without_sampling(token_id, lexicon)?;
        self.sample_next_token(sampling, draws)
    }

    /// Runs one decode token through all chunks and `output_head` without
    /// sampling, useful when a test wants to inspect full fp32 logits.
    pub fn step_decode_without_sampling(
        &mut self,
        token_id: u32,
        lexicon: &PackedTernaryLexicon,
    ) -> Result<(), DecoderRunError> {
        self.check_capacity(1)?;
        lexicon.write_channel_major_meanings(
            &[token_id],
            &mut self.prompt_scratch_fp16[..self.config.hidden_channels],
        )?;
        self.run_width_step(1)?;
        self.output_head.predict()?;
        Ok(())
    }

    /// Copies all vocabulary logits from `output_head` into f32 for accuracy
    /// verification against the GPU reference. Not used in the hot decode path.
    pub fn read_output_head_logits(&self) -> Result<Vec<f32>, DecoderRunError> {
        let slice_count = self.config.lexicon_slice_count;
        let first_name = logits_slice_name(0);
        let slice_length = self
            .output_head
            .interface()
            .output_index(&first_name)
            .map(|index| self.output_head.interface().outputs()[index].channel_count())
            .ok_or(DecoderRunError::MissingNamedFeature {
                feature_name: first_name,
            })?;
        let mut all_logits = Vec::with_capacity(slice_length * slice_count);
        let mut slice_buffer = vec![0_u16; slice_length];
        for slice_index in 0..slice_count {
            let output_name = logits_slice_name(slice_index);
            self.output_head
                .read_output(&output_name, &mut slice_buffer)?;
            all_logits.extend(f16_bits_slice_to_f32(&slice_buffer));
        }
        Ok(all_logits)
    }

    /// Checks every declared function in every chunk (loading any deferred
    /// buckets first) plus `output_head` and returns the total count of
    /// operations placed off the Neural Engine.
    pub fn total_operations_off_neural_engine(&mut self) -> Result<usize, DecoderRunError> {
        let bucket_count = self.widths_descending.len();
        for bucket_index in 0..bucket_count {
            self.ensure_bucket_loaded(bucket_index)?;
        }
        let mut off_count = self
            .output_head
            .placement_report()?
            .operations_off_neural_engine()
            .len();
        for chunk in &mut self.chunks {
            for bucket in &mut chunk.buckets {
                off_count += bucket
                    .program_mut()?
                    .placement_report()?
                    .operations_off_neural_engine()
                    .len();
            }
        }
        Ok(off_count)
    }

    /// Loads and zero-copy-aliases `bucket_index` across every chunk in
    /// parallel on first use, returning immediately once already resident.
    pub fn ensure_bucket_loaded(&mut self, bucket_index: usize) -> Result<(), DecoderRunError> {
        if self.chunks[0].buckets[bucket_index].is_loaded() {
            return Ok(());
        }
        let specs = collect_lazy_bucket_specs(&self.chunks, bucket_index)?;
        let loaded_programs = load_bucket_specs_in_parallel(&specs)?;
        self.install_loaded_bucket(bucket_index, loaded_programs)
    }

    /// Collects lazy load descriptors for every distinct requested width whose
    /// bucket is not yet resident, so callers can compile multiple buckets (and
    /// a vision tower) concurrently in one thread scope.
    pub fn unloaded_bucket_specs_for_widths(
        &self,
        widths: &[usize],
    ) -> Result<Vec<(usize, Vec<LazyChunkBucketSpec>)>, DecoderRunError> {
        let mut pending = Vec::new();
        for &width in widths {
            let Some(bucket_index) = self.chunks[0].bucket_index(width) else {
                continue;
            };
            if self.chunks[0].buckets[bucket_index].is_loaded() {
                continue;
            }
            if pending
                .iter()
                .any(|(seen_index, _)| *seen_index == bucket_index)
            {
                continue;
            }
            let specs = collect_lazy_bucket_specs(&self.chunks, bucket_index)?;
            pending.push((bucket_index, specs));
        }
        Ok(pending)
    }

    /// Installs programs loaded from [`Self::unloaded_bucket_specs_for_widths`]
    /// into `bucket_index` and binds their zero-copy IOSurface aliases.
    pub fn install_loaded_bucket(
        &mut self,
        bucket_index: usize,
        loaded_programs: Vec<CoreMlGraphProgram>,
    ) -> Result<(), DecoderRunError> {
        for (chunk, program) in self.chunks.iter_mut().zip(loaded_programs) {
            chunk.buckets[bucket_index].program = Some(program);
        }
        alias_chunk_surfaces_for_bucket(&mut self.chunks, bucket_index)
    }

    fn check_capacity(&self, add_tokens: usize) -> Result<(), DecoderRunError> {
        if self.position + add_tokens > self.config.context_slots {
            return Err(DecoderRunError::ContextFull {
                held_token_count: self.position,
                read_token_count: add_tokens,
                slot_count: self.config.context_slots,
            });
        }
        Ok(())
    }

    fn run_width_step(&mut self, step_width: usize) -> Result<(), DecoderRunError> {
        let bucket_index = self.chunks[0]
            .bucket_index(step_width)
            .ok_or(DecoderRunError::MissingSingleTokenFunction)?;
        self.ensure_bucket_loaded(bucket_index)?;
        let element_count = self.config.hidden_channels * step_width;
        self.chunks[0].buckets[bucket_index]
            .program_mut()?
            .write_input(
                HIDDEN_STATES_NAME,
                &self.prompt_scratch_fp16[..element_count],
            )?;
        let tables = rotary_tables(
            self.position,
            step_width,
            self.config.rotary_pair_count,
            self.config.rotary_base,
        );
        let cosines_fp16 = f32_slice_to_f16_bits(&tables.cosines);
        let sines_fp16 = f32_slice_to_f16_bits(&tables.sines);
        let slot_start = [self.position as i32];
        for chunk in &mut self.chunks {
            let has_attention = chunk.has_attention;
            let program = chunk.buckets[bucket_index].program_mut()?;
            if has_attention {
                program.write_input(ROTARY_COSINES_NAME, &cosines_fp16)?;
                program.write_input(ROTARY_SINES_NAME, &sines_fp16)?;
                program.write_input(CONTEXT_MASK_NAME, &self.context_mask_fp16)?;
                program.write_int32_input(SLOT_START_NAME, &slot_start)?;
            }
            program.predict_with_state(&mut chunk.state)?;
        }
        for slot in &mut self.context_mask_fp16[self.position..self.position + step_width] {
            *slot = 0;
        }
        self.position += step_width;
        Ok(())
    }
}

fn validate_chunk_widths(chunks: &[StatefulChunk]) -> Result<Vec<usize>, DecoderRunError> {
    let Some(first_chunk) = chunks.first() else {
        return Err(DecoderRunError::EmptyChunkStack);
    };
    let expected_widths = first_chunk.widths();
    if !expected_widths.contains(&1) {
        return Err(DecoderRunError::MissingSingleTokenFunction);
    }
    for (chunk_index, chunk) in chunks.iter().enumerate().skip(1) {
        let actual_widths = chunk.widths();
        if actual_widths != expected_widths {
            return Err(DecoderRunError::MismatchedChunkWidths {
                chunk_index,
                expected_widths,
                actual_widths,
            });
        }
    }
    Ok(expected_widths)
}

fn collect_lazy_bucket_specs(
    chunks: &[StatefulChunk],
    bucket_index: usize,
) -> Result<Vec<LazyChunkBucketSpec>, DecoderRunError> {
    let mut specs = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let spec = chunk.buckets[bucket_index]
            .lazy_spec
            .clone()
            .ok_or(DecoderRunError::MissingSingleTokenFunction)?;
        specs.push(spec);
    }
    Ok(specs)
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

fn load_bucket_specs_in_parallel(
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

fn alias_chunk_surfaces_for_bucket(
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

fn alias_chunk_surfaces(
    chunks: &mut [StatefulChunk],
    output_head: &mut CoreMlGraphProgram,
) -> Result<(), DecoderRunError> {
    let bucket_count = chunks[0].buckets.len();
    for bucket_index in 0..bucket_count {
        if chunks[0].buckets[bucket_index].is_loaded() {
            alias_chunk_surfaces_for_bucket(chunks, bucket_index)?;
        }
    }
    let last_chunk = &chunks[chunks.len() - 1];
    let reply_bucket_index = last_chunk
        .bucket_index(1)
        .ok_or(DecoderRunError::MissingSingleTokenFunction)?;
    let last_reply_program = last_chunk.buckets[reply_bucket_index].program()?;
    output_head.alias_input_to_output(
        FINAL_HIDDEN_STATES_NAME,
        last_reply_program,
        LAYER_OUTPUTS_NAME,
    )?;
    Ok(())
}

fn overwrite_visual_columns(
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

/// Picks the largest supported bucket width `<= remaining_tokens` (assuming
/// `widths_descending` is sorted largest-first and ends with `1`).
pub(crate) fn largest_fitting_width(widths_descending: &[usize], remaining_tokens: usize) -> usize {
    for &width in widths_descending {
        if width <= remaining_tokens {
            return width;
        }
    }
    1
}

#[cfg(test)]
#[path = "stateful_decoder_stack_tests.rs"]
mod tests;
