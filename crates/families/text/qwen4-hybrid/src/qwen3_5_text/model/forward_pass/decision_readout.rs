//! Read-only hidden-state and output-embedding accessors for installed-model
//! contract verification (`qwen_decision_readout`).
//!
//! Decision families (`clef`, `kev`) now run their own self-contained dense
//! backbone inside `qwen-decision-backbone` and no longer depend on
//! `qwen-backbone`.

use crate::qwen3_5_core::model::target_forward_graph::{
    Qwen3_5ForwardPositions, Qwen3_5TargetForwardGraph,
};
use mlx_bridge::{MlxArray, MlxDtype};

use crate::qwen3_5_text::PerformanceAttribution;
use crate::qwen3_5_text::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::model::{Qwen3_5Model, RequestDecoderStateStack, TextExecutionError};

impl Qwen3_5Model {
    #[must_use]
    pub fn hidden_size(&self) -> u32 {
        self.config.hidden_size()
    }

    #[must_use]
    pub fn vocabulary_size(&self) -> u32 {
        self.config.vocabulary_size()
    }

    pub fn final_normalized_hidden_states(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        let (token_indices, token_count) = self.validated_chunk_token_indices(
            token_ids,
            starting_position_tokens,
            request_decoder_state,
        )?;
        let mut disabled_performance_attribution = PerformanceAttribution::disabled();
        let forward_output = self
            .build_target_forward_graph_from_token_indices_with_position_offsets(
                &token_indices,
                Qwen3_5ForwardPositions {
                    token_count,
                    starting_position_tokens,
                    token_position_offsets: None,
                    host_token_ids: Some(token_ids),
                },
                request_decoder_state,
                None,
                Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                &mut disabled_performance_attribution,
                false,
            )?;
        let normalized_hidden_states = self.runtime.rms_norm(
            forward_output.pre_final_normalization_hidden_states(),
            &self.weights.final_normalization_weight,
            f32::from_bits(self.config.rms_norm_epsilon_bits()),
        )?;
        let float32_hidden_states = self
            .runtime
            .astype(&normalized_hidden_states, MlxDtype::Float32)?;
        let readout_rows = self.runtime.reshape(
            &float32_hidden_states,
            &[token_count, self.config.hidden_size() as i32],
        )?;
        self.evaluate_forward_state(&readout_rows, request_decoder_state)?;
        Ok(readout_rows)
    }

    pub fn output_embedding_rows(&self, token_ids: &[u32]) -> Result<MlxArray, TextExecutionError> {
        if token_ids.is_empty() {
            return Err(TextExecutionError::InvalidInput {
                description: "an output-embedding read needs at least one token",
            });
        }
        let mut row_ids = Vec::with_capacity(token_ids.len());
        for token_id in token_ids {
            if *token_id >= self.config.vocabulary_size() {
                return Err(TextExecutionError::InvalidInput {
                    description: "token ID is outside the output projection",
                });
            }
            row_ids.push(*token_id as i32);
        }
        let selected_rows = self
            .weights
            .language_model_head_weights
            .dequantized_rows(&self.runtime, &row_ids)
            .ok_or(TextExecutionError::InvalidInput {
                description: "a codebook-encoded output projection has no readable rows",
            })??;
        let float32_rows = self.runtime.astype(&selected_rows, MlxDtype::Float32)?;
        self.runtime.evaluate_arrays(&[&float32_rows])?;
        Ok(float32_rows)
    }
}
