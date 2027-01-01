//! Opaque Flash-Next forward dispatch hooks and shared-input projection fusion
//! on [`Qwen3_5ModelBase`] (issue #3430).

use mlx_bridge::MlxArray;
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::TextExecutionError;

use super::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::flash_next_attachments::{
    FlashNextDebugSlot, GroupedRmsNormSpec,
};
use crate::qwen3_5_core::model_math::fused_projections::{
    FusedProjectionCounts, fuse_decoder_layer_shared_projections,
};

impl Qwen3_5ModelBase {
    fn flash_next_slot(&self) -> Option<&dyn FlashNextDebugSlot> {
        self.optional_accelerators
            .flash_next_accelerators
            .as_deref()
    }

    pub fn dispatch_grouped_rms_norm_or_composed(
        &self,
        norm_input: &MlxArray,
        norm_scale: &MlxArray,
        grouped_rms_norm_spec: GroupedRmsNormSpec,
    ) -> Result<MlxArray, TextExecutionError> {
        let flash_next = self
            .flash_next_slot()
            .ok_or(TextExecutionError::InvalidInput {
                description: "grouped RMSNorm requires Flash-Next accelerators to be installed",
            })?;
        flash_next.grouped_rms_norm_or_composed(self, norm_input, norm_scale, grouped_rms_norm_spec)
    }

    pub fn dispatch_precise_sigmoid_gate_or_composed(
        &self,
        normalized_output: &MlxArray,
        output_gate: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let flash_next = self
            .flash_next_slot()
            .ok_or(TextExecutionError::InvalidInput {
                description:
                    "precise sigmoid gate requires Flash-Next accelerators to be installed",
            })?;
        flash_next.precise_sigmoid_gate_or_composed(self, normalized_output, output_gate)
    }

    pub fn dispatch_record_forward_tokens(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        token_ids: Vec<u32>,
    ) -> Result<(), TextExecutionError> {
        match self.flash_next_slot() {
            Some(flash_next) => {
                flash_next.record_forward_tokens(self, request_decoder_state, token_ids)
            }
            None => Ok(()),
        }
    }

    pub fn dispatch_decoder_layer_input(
        &self,
        embeddings: MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.flash_next_slot() {
            Some(flash_next) => flash_next.decoder_layer_input(self, embeddings),
            None => Ok(embeddings),
        }
    }

    pub fn dispatch_embed_forward_tokens_with_host_ids(
        &self,
        token_indices: &MlxArray,
        host_token_ids: Option<&[u32]>,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        match self.flash_next_slot() {
            Some(flash_next) => flash_next.embed_forward_tokens_with_host_ids(
                self,
                token_indices,
                host_token_ids,
                request_decoder_state,
            ),
            None => self.context_free_token_meanings_with_host_ids(token_indices, host_token_ids),
        }
    }

    /// Concatenates eligible sibling dense projections that share one input
    /// tensor (hyper-connection `mix_down + write_back`, linear-attention
    /// `in_proj_qkv + z + b + a`, full-attention `q + k + v`) across every
    /// materialized decoder layer, dropping shard-map and replaced handles so
    /// the original weights are freed immediately.
    pub fn fuse_shared_input_projections(&mut self) -> FusedProjectionCounts {
        let (allow_attention_fusion, allow_linear_output_gate_fusion) =
            self.shared_projection_fusion_policy();
        self.weights.release_model_shard_maps();
        let mut fused_projection_counts = FusedProjectionCounts::default();
        for layer in &mut self.weights.decoder_layer_weights {
            match fuse_decoder_layer_shared_projections(
                &self.runtime,
                layer,
                allow_attention_fusion,
                allow_linear_output_gate_fusion,
            ) {
                Ok(layer_counts) => fused_projection_counts.add_assign(layer_counts),
                Err(fusion_error) => {
                    tracing::warn!(%fusion_error, "skipping shared-input projection fusion for layer");
                }
            }
        }
        self.optional_accelerators.fused_projection_padding_bytes = self
            .optional_accelerators
            .fused_projection_padding_bytes
            .saturating_add(fused_projection_counts.added_padding_bytes);
        if fused_projection_counts.total() > 0 {
            let _ = self
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
        fused_projection_counts
    }
}
