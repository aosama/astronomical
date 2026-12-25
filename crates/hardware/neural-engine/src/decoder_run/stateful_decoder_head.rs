//! Output-head dispatch for [`super::stateful_decoder_stack::StatefulDecoderStack`],
//! supporting both the pure-ANE `output_head.mlmodelc` and the optional hybrid
//! Metal GPU 2-bit ternary tied LM head (`#3481`) with instant runtime fallback.

use std::path::PathBuf;

use super::locked_surface_sampling::{
    FilteredTargetDistribution, SamplingParameters, filtered_distributions_from_output_head,
    sample_from_fp16_slices, sample_from_output_head, top_k_candidates_from_output_head,
};
use super::metal_ternary_lm_head::MetalTernaryLmHead;
use super::run_error::DecoderRunError;
use super::stateful_chunk_wiring::StatefulChunk;
use super::token_sampling::SeededDraws;
use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use crate::documents::decoder_layer::deltanet_layer::LAYER_OUTPUTS_NAME;
use crate::documents::dflash_drafter::DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME;
use crate::documents::vocabulary_head::{FINAL_HIDDEN_STATES_NAME, logits_slice_name};
use crate::graph_interface::GraphInterface;
use crate::weights::half_precision::f16_bits_slice_to_f32;

/// Deferred descriptor for loading an auxiliary function (`verify_<W>` or
/// `draft_<W-1>`) from a multifunction `output_head.mlmodelc`.
#[derive(Clone, Debug)]
pub struct LazyOutputHeadFunctionSpec {
    pub model_path: PathBuf,
    pub function_name: String,
    pub interface: GraphInterface,
    pub compute_units: CoreMlComputeUnits,
}

/// Loads one deferred multifunction output-head function (`verify_<W>` or
/// `draft_<W-1>`) from disk. Exposed so callers can pre-compile speculative
/// heads alongside decoder chunks with bounded concurrency and progress ticks.
pub fn load_lazy_output_head_function_spec(
    spec: &LazyOutputHeadFunctionSpec,
) -> Result<CoreMlGraphProgram, DecoderRunError> {
    Ok(CoreMlGraphProgram::load_function(
        &spec.model_path,
        Some(&spec.function_name),
        spec.interface.clone(),
        spec.compute_units,
    )?)
}

/// Coordinates vocabulary projection between the pure-ANE Core ML output head
/// and an optional Metal GPU 2-bit ternary tied LM head.
pub(super) struct DecoderOutputHeadRunner {
    ane_output_head: CoreMlGraphProgram,
    verify_head_spec: Option<LazyOutputHeadFunctionSpec>,
    verify_head: Option<CoreMlGraphProgram>,
    aliased_verify_tier_slots: Option<usize>,
    draft_head_spec: Option<LazyOutputHeadFunctionSpec>,
    draft_head: Option<CoreMlGraphProgram>,
    aliased_draft_producer_address: Option<usize>,
    metal_lm_head: Option<MetalTernaryLmHead>,
    prefer_metal_lm_head: bool,
    last_prediction_used_metal: bool,
    lexicon_slice_count: usize,
}

impl DecoderOutputHeadRunner {
    pub(super) fn new(ane_output_head: CoreMlGraphProgram, lexicon_slice_count: usize) -> Self {
        Self {
            ane_output_head,
            verify_head_spec: None,
            verify_head: None,
            aliased_verify_tier_slots: None,
            draft_head_spec: None,
            draft_head: None,
            aliased_draft_producer_address: None,
            metal_lm_head: None,
            prefer_metal_lm_head: false,
            last_prediction_used_metal: false,
            lexicon_slice_count,
        }
    }

    pub(super) fn configure_speculative_functions(
        &mut self,
        verify_spec: LazyOutputHeadFunctionSpec,
        draft_spec: LazyOutputHeadFunctionSpec,
    ) {
        self.verify_head_spec = Some(verify_spec);
        self.draft_head_spec = Some(draft_spec);
    }

    pub(super) fn are_speculative_heads_loaded(&self) -> bool {
        self.verify_head.is_some() && self.draft_head.is_some()
    }

    pub(super) fn unloaded_speculative_head_specs(
        &self,
    ) -> (
        Option<LazyOutputHeadFunctionSpec>,
        Option<LazyOutputHeadFunctionSpec>,
    ) {
        let verify_spec = if self.verify_head.is_none() {
            self.verify_head_spec.clone()
        } else {
            None
        };
        let draft_spec = if self.draft_head.is_none() {
            self.draft_head_spec.clone()
        } else {
            None
        };
        (verify_spec, draft_spec)
    }

    pub(super) fn install_loaded_speculative_heads(
        &mut self,
        verify_head: Option<CoreMlGraphProgram>,
        draft_head: Option<CoreMlGraphProgram>,
    ) {
        if let Some(program) = verify_head {
            self.verify_head = Some(program);
            self.aliased_verify_tier_slots = None;
        }
        if let Some(program) = draft_head {
            self.draft_head = Some(program);
            self.aliased_draft_producer_address = None;
        }
    }

    pub(super) fn ensure_verify_head_loaded(
        &mut self,
        last_chunk_verify_program: &CoreMlGraphProgram,
        tier_slots: usize,
    ) -> Result<&mut CoreMlGraphProgram, DecoderRunError> {
        if self.verify_head.is_none() {
            let spec =
                self.verify_head_spec
                    .as_ref()
                    .ok_or(DecoderRunError::MissingNamedFeature {
                        feature_name: "output_head.verify".to_owned(),
                    })?;
            let program = CoreMlGraphProgram::load_function(
                &spec.model_path,
                Some(&spec.function_name),
                spec.interface.clone(),
                spec.compute_units,
            )?;
            self.verify_head = Some(program);
            self.aliased_verify_tier_slots = None;
        }
        let verify_head = self.verify_head.as_mut().expect("verify_head loaded");
        if self.aliased_verify_tier_slots != Some(tier_slots) {
            verify_head.alias_input_to_output(
                FINAL_HIDDEN_STATES_NAME,
                last_chunk_verify_program,
                LAYER_OUTPUTS_NAME,
            )?;
            self.aliased_verify_tier_slots = Some(tier_slots);
        }
        Ok(verify_head)
    }

    pub(super) fn predict_verify_and_extract_distributions(
        &mut self,
        last_chunk_verify_program: &CoreMlGraphProgram,
        tier_slots: usize,
        verify_width: usize,
        sampling: SamplingParameters,
    ) -> Result<Vec<FilteredTargetDistribution>, DecoderRunError> {
        let slice_count = self.lexicon_slice_count;
        let verify_head = self.ensure_verify_head_loaded(last_chunk_verify_program, tier_slots)?;
        verify_head.predict()?;
        filtered_distributions_from_output_head(verify_head, slice_count, verify_width, sampling)
    }

    fn ensure_draft_head_loaded(&mut self) -> Result<&mut CoreMlGraphProgram, DecoderRunError> {
        if self.draft_head.is_none() {
            let spec =
                self.draft_head_spec
                    .as_ref()
                    .ok_or(DecoderRunError::MissingNamedFeature {
                        feature_name: "output_head.draft".to_owned(),
                    })?;
            let program = CoreMlGraphProgram::load_function(
                &spec.model_path,
                Some(&spec.function_name),
                spec.interface.clone(),
                spec.compute_units,
            )?;
            self.draft_head = Some(program);
            self.aliased_draft_producer_address = None;
        }
        Ok(self.draft_head.as_mut().expect("draft_head loaded"))
    }

    pub(super) fn predict_draft_top_k_candidates(
        &mut self,
        proposal_hidden_fp16: &[u16],
        proposal_slots: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), DecoderRunError> {
        let slice_count = self.lexicon_slice_count;
        let draft_head = self.ensure_draft_head_loaded()?;
        draft_head.write_input(FINAL_HIDDEN_STATES_NAME, proposal_hidden_fp16)?;
        draft_head.predict()?;
        top_k_candidates_from_output_head(draft_head, slice_count, proposal_slots, top_k)
    }

    /// Zero-copy aliases `draft_head`'s `final_hidden_states` input directly
    /// onto `drafter_program`'s `proposal_hidden` output IOSurface once, then
    /// predicts and extracts top-k candidates without copying `[H, W-1]` through host RAM.
    pub(super) fn predict_draft_top_k_from_aliased_producer(
        &mut self,
        drafter_program: &CoreMlGraphProgram,
        proposal_slots: usize,
        top_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), DecoderRunError> {
        let slice_count = self.lexicon_slice_count;
        let producer_address = drafter_program.native_handle_address();
        let needs_alias = self.aliased_draft_producer_address != Some(producer_address);
        let draft_head = self.ensure_draft_head_loaded()?;
        if needs_alias {
            draft_head.alias_input_to_output(
                FINAL_HIDDEN_STATES_NAME,
                drafter_program,
                DRAFTER_PROPOSAL_HIDDEN_OUTPUT_NAME,
            )?;
        }
        draft_head.predict()?;
        let result =
            top_k_candidates_from_output_head(draft_head, slice_count, proposal_slots, top_k);
        if needs_alias {
            self.aliased_draft_producer_address = Some(producer_address);
        }
        result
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
