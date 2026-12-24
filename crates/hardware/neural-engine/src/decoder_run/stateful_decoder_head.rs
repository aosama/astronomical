//! Output-head dispatch for [`super::stateful_decoder_stack::StatefulDecoderStack`],
//! supporting both the pure-ANE `output_head.mlmodelc` and the optional hybrid
//! Metal GPU 2-bit ternary tied LM head (`#3481`) with instant runtime fallback.

use super::locked_surface_sampling::{
    SamplingParameters, sample_from_fp16_slices, sample_from_output_head,
};
use super::metal_ternary_lm_head::MetalTernaryLmHead;
use super::run_error::DecoderRunError;
use super::stateful_chunk_wiring::StatefulChunk;
use super::token_sampling::SeededDraws;
use crate::core_ml::CoreMlGraphProgram;
use crate::documents::decoder_layer::deltanet_layer::LAYER_OUTPUTS_NAME;
use crate::documents::vocabulary_head::{FINAL_HIDDEN_STATES_NAME, logits_slice_name};
use crate::weights::half_precision::f16_bits_slice_to_f32;

/// Coordinates vocabulary projection between the pure-ANE Core ML output head
/// and an optional Metal GPU 2-bit ternary tied LM head.
pub(super) struct DecoderOutputHeadRunner {
    ane_output_head: CoreMlGraphProgram,
    metal_lm_head: Option<MetalTernaryLmHead>,
    prefer_metal_lm_head: bool,
    last_prediction_used_metal: bool,
    lexicon_slice_count: usize,
}

impl DecoderOutputHeadRunner {
    pub(super) fn new(ane_output_head: CoreMlGraphProgram, lexicon_slice_count: usize) -> Self {
        Self {
            ane_output_head,
            metal_lm_head: None,
            prefer_metal_lm_head: false,
            last_prediction_used_metal: false,
            lexicon_slice_count,
        }
    }

    pub(super) fn ane_program_mut(&mut self) -> &mut CoreMlGraphProgram {
        &mut self.ane_output_head
    }

    pub(super) fn attach_metal_lm_head(&mut self, head: MetalTernaryLmHead, prefer: bool) {
        self.metal_lm_head = Some(head);
        self.prefer_metal_lm_head = prefer;
    }

    pub(super) fn set_prefer_metal_lm_head(&mut self, prefer: bool) {
        self.prefer_metal_lm_head = prefer;
    }

    pub(super) fn uses_metal_lm_head(&self) -> bool {
        self.prefer_metal_lm_head && self.metal_lm_head.is_some()
    }

    pub(super) fn predict_from_last_chunk(
        &mut self,
        chunks: &[StatefulChunk],
        last_step_tier_slots: usize,
        last_step_width: usize,
        hidden_scratch: &mut [u16],
    ) -> Result<(), DecoderRunError> {
        if self.prefer_metal_lm_head
            && let Some(metal_head) = self.metal_lm_head.as_mut()
        {
            copy_final_hidden_column(
                chunks,
                last_step_tier_slots,
                last_step_width,
                hidden_scratch,
            )?;
            metal_head.compute_logits_from_hidden_fp16(hidden_scratch)?;
            self.last_prediction_used_metal = true;
            return Ok(());
        }
        if last_step_width > 1 {
            copy_final_hidden_column(
                chunks,
                last_step_tier_slots,
                last_step_width,
                hidden_scratch,
            )?;
            self.ane_output_head
                .write_input(FINAL_HIDDEN_STATES_NAME, hidden_scratch)?;
        }
        self.ane_output_head.predict()?;
        self.last_prediction_used_metal = false;
        Ok(())
    }

    pub(super) fn sample_next_token(
        &self,
        sampling: SamplingParameters,
        draws: &mut SeededDraws,
    ) -> Result<u32, DecoderRunError> {
        if self.last_prediction_used_metal
            && let Some(metal_head) = self.metal_lm_head.as_ref()
        {
            return Ok(sample_from_fp16_slices(
                &[metal_head.logits_fp16()],
                sampling,
                draws,
            )?);
        }
        sample_from_output_head(
            &self.ane_output_head,
            self.lexicon_slice_count,
            0,
            sampling,
            draws,
        )
    }

    pub(super) fn read_logits_f32(&self) -> Result<Vec<f32>, DecoderRunError> {
        if self.last_prediction_used_metal
            && let Some(metal_head) = self.metal_lm_head.as_ref()
        {
            return Ok(f16_bits_slice_to_f32(metal_head.logits_fp16()));
        }
        let first_name = logits_slice_name(0);
        let slice_length = self
            .ane_output_head
            .interface()
            .output_index(&first_name)
            .map(|index| self.ane_output_head.interface().outputs()[index].channel_count())
            .ok_or(DecoderRunError::MissingNamedFeature {
                feature_name: first_name,
            })?;
        let mut all_logits = Vec::with_capacity(slice_length * self.lexicon_slice_count);
        let mut slice_buffer = vec![0_u16; slice_length];
        for slice_index in 0..self.lexicon_slice_count {
            let output_name = logits_slice_name(slice_index);
            self.ane_output_head
                .read_output(&output_name, &mut slice_buffer)?;
            all_logits.extend(f16_bits_slice_to_f32(&slice_buffer));
        }
        Ok(all_logits)
    }
}

fn copy_final_hidden_column(
    chunks: &[StatefulChunk],
    tier_slots: usize,
    step_width: usize,
    destination: &mut [u16],
) -> Result<(), DecoderRunError> {
    let last_chunk = chunks.last().ok_or(DecoderRunError::EmptyChunkStack)?;
    let bucket_index = last_chunk
        .bucket_index_for_tier(tier_slots, step_width)
        .ok_or(DecoderRunError::MissingTierBucket {
            tier_slots,
            token_count: step_width,
        })?;
    let locked = last_chunk.buckets[bucket_index]
        .program()?
        .lock_output_surface(LAYER_OUTPUTS_NAME)?;
    locked.copy_column(step_width - 1, destination);
    Ok(())
}
