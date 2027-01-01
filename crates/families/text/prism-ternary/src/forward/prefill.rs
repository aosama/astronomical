//! Embedding, chunked prefill, boundary checkpointing, and logits projection
//! for `PrismTernaryModel`.

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use text_generation::execution_error::TextExecutionError;
use text_generation::{
    AstroSsdPromptCacheBoundaryCheckpoint, AstroSsdPromptCacheBoundaryCheckpointCollector,
    RequestDecoderStateStack,
};

use super::model::PrismTernaryModel;

/// Output of one prefill chunk with optional `astro_ssd_prompt_cache`
/// boundary checkpoints.
pub struct PrismPrefillChunkOutcome {
    pub logits: MlxArray,
    pub boundary_checkpoints: Vec<AstroSsdPromptCacheBoundaryCheckpoint>,
}

impl PrismTernaryModel {
    pub fn embed_tokens(&self, token_ids: &[u32]) -> Result<MlxArray, TextExecutionError> {
        let token_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let indices = self
            .runtime
            .array_from_i32(&token_i32, &[1, token_ids.len() as i32])?;
        self.embed_token_array(&indices)
    }

    pub fn embed_token_array(&self, indices: &MlxArray) -> Result<MlxArray, TextExecutionError> {
        let raw_rows = self
            .weights
            .embedding_weights
            .gather_rows(&self.runtime, indices)?;
        match &self.weights.embedding_rotation {
            Some(rotation) => Ok(rotation.rotate_inverse(&self.runtime, &raw_rows)?),
            None => Ok(raw_rows),
        }
    }

    pub fn forward_chunk_lazy(
        &self,
        token_ids: &[u32],
        position_offset: u32,
        decoder_state: &mut RequestDecoderStateStack,
        mut boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count =
            i32::try_from(token_ids.len()).map_err(|_| TextExecutionError::InvalidInput {
                description: "Prism token chunk length exceeds int32",
            })?;
        let rope_offset =
            i32::try_from(position_offset).map_err(|_| TextExecutionError::InvalidInput {
                description: "Prism rope offset exceeds int32",
            })?;
        let mut hidden = self.embed_tokens(token_ids)?;
        for layer_index in 0..self.config.layer_count() as usize {
            let guard = self.layer_weights(layer_index)?;
            let layer_state = decoder_state
                .layer_mut(layer_index)
                .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
            hidden = self.forward_decoder_layer(
                &hidden,
                token_count,
                rope_offset,
                layer_index,
                guard.layer(),
                layer_state,
                boundary_collector.as_deref_mut(),
                attribution,
            )?;
        }
        self.final_vocabulary_logits(&hidden, token_count)
    }

    pub fn forward_chunk(
        &self,
        token_ids: &[u32],
        position_offset: u32,
        decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        let mut attribution = PerformanceAttribution::disabled();
        let logits = self.forward_chunk_lazy(
            token_ids,
            position_offset,
            decoder_state,
            None,
            &mut attribution,
        )?;
        self.runtime.evaluate_arrays(&[&logits])?;
        Ok(logits)
    }

    pub fn prefill_chunk_with_boundary_checkpoints(
        &self,
        token_ids: &[u32],
        position_offset: u32,
        decoder_state: &mut RequestDecoderStateStack,
        boundary_positions: Vec<usize>,
        checkpoint_interval_tokens: usize,
        attribution: &mut PerformanceAttribution,
    ) -> Result<PrismPrefillChunkOutcome, TextExecutionError> {
        let mut collector = AstroSsdPromptCacheBoundaryCheckpointCollector::new(
            boundary_positions,
            self.astro_decoder_state_cache_layout
                .boundary_tensor_count(),
            checkpoint_interval_tokens,
        )?;
        let logits = self.forward_chunk_lazy(
            token_ids,
            position_offset,
            decoder_state,
            Some(&mut collector),
            attribution,
        )?;
        let mut evaluation_arrays: Vec<&MlxArray> = vec![&logits];
        evaluation_arrays.extend(collector.evaluation_arrays());
        self.runtime.evaluate_arrays(&evaluation_arrays)?;
        drop(evaluation_arrays);
        let boundary_checkpoints = collector.complete()?;
        Ok(PrismPrefillChunkOutcome {
            logits,
            boundary_checkpoints,
        })
    }

    pub fn final_vocabulary_logits(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let hidden_size = hidden_states.shape()[2];
        let last_hidden = self.runtime.slice(
            hidden_states,
            &[0, token_count - 1, 0],
            &[1, token_count, hidden_size],
            &[1, 1, 1],
        )?;
        self.normalized_vocabulary_logits_for_every_row(&last_hidden)
    }

    pub fn normalized_vocabulary_logits_for_every_row(
        &self,
        hidden_states: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let normalized = self.runtime.rms_norm(
            hidden_states,
            &self.weights.final_normalization_weight,
            self.rms_norm_epsilon(),
        )?;
        let raw_logits = self.project(&normalized, &self.weights.output_head)?;
        if raw_logits.dtype() == MlxDtype::Float32 {
            Ok(raw_logits)
        } else {
            Ok(self.runtime.astype(&raw_logits, MlxDtype::Float32)?)
        }
    }
}
