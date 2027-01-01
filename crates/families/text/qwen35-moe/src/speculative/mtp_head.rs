//! Clean 1-lane in-checkpoint MoE multi-token-prediction head drafting
//! (`language_model.mtp.*`) over whole experts plus the gated shared expert.

use engine_core::astro_decoder_state_cache::FullAttentionKeyValueState;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::hybrid_model::{HybridKernelState, run_hybrid_full_attention_sdpa};

use crate::forward::Qwen35MoeModel;
use crate::weights::MoeMtpHeadWeights;

/// Output logits and normalized hidden state from one 1-lane MoE MTP head step.
pub struct MoeMtpHeadOutput {
    pub logits: MlxArray,
    pub hidden_states: MlxArray,
}

impl Qwen35MoeModel {
    /// Runs the fused 1-lane MoE MTP head over `(token_indices, preceding_hidden)`.
    pub fn forward_moe_mtp_head(
        &self,
        head: &MoeMtpHeadWeights,
        token_indices: &MlxArray,
        preceding_hidden: &MlxArray,
        kv_state: &mut FullAttentionKeyValueState,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MoeMtpHeadOutput, TextExecutionError> {
        let eps = self.rms_norm_epsilon();
        let fused = self.fuse_mtp_head_inputs(head, token_indices, preceding_hidden, eps)?;
        let token_count = token_indices.shape()[1];
        let (attn_out, config) =
            self.forward_mtp_head_attention(head, &fused, token_count, kv_state, eps)?;
        let (last_fused, last_attn) = self.slice_last_token_pair(fused, attn_out, token_count)?;
        let residual = self.runtime.add(&last_fused, &last_attn)?;
        let ff_in = self.runtime.rms_norm(
            &residual,
            &head.layer.post_attention_normalization_weight,
            eps,
        )?;
        let ff_out =
            self.forward_whole_experts(&ff_in, &head.feed_forward, &head.experts, attribution)?;
        let refined = self.runtime.add(&residual, &ff_out)?;
        let normalized = self
            .runtime
            .rms_norm(&refined, &head.layer.final_norm_scale, eps)?;
        let logits = self.project(&normalized, &self.weights.output_head)?;
        let _ = HybridKernelState::full_attention_geometry(config);
        Ok(MoeMtpHeadOutput {
            logits,
            hidden_states: normalized,
        })
    }

    fn fuse_mtp_head_inputs(
        &self,
        head: &MoeMtpHeadWeights,
        token_indices: &MlxArray,
        preceding_hidden: &MlxArray,
        eps: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        let embeddings = self.embed_token_array(token_indices)?;
        let norm_embed =
            self.runtime
                .rms_norm(&embeddings, &head.layer.embedding_norm_scale, eps)?;
        let norm_hidden = self.runtime.astype(
            &self
                .runtime
                .rms_norm(preceding_hidden, &head.layer.hidden_norm_scale, eps)?,
            norm_embed.dtype(),
        )?;
        let joined = self
            .runtime
            .concatenate_axis(&[&norm_embed, &norm_hidden], -1)?;
        self.project(&joined, &head.layer.fusion_projection)
    }

    fn forward_mtp_head_attention(
        &self,
        head: &MoeMtpHeadWeights,
        fused: &MlxArray,
        token_count: i32,
        kv_state: &mut FullAttentionKeyValueState,
        eps: f32,
    ) -> Result<
        (
            MlxArray,
            text_generation::layers::hybrid_model::HybridLayerConfig,
        ),
        TextExecutionError,
    > {
        let attn_in = self
            .runtime
            .rms_norm(fused, &head.layer.input_normalization_weight, eps)?;
        let rope_offset = kv_state.offset_tokens();
        let (rq, rk, tv, gate) = self.project_and_rotate_full_qkv(
            &attn_in,
            &head.layer.attention,
            token_count,
            rope_offset,
            None,
        )?;
        let mut config = self.hybrid_layer_config();
        config.attention_logit_scale = self.attention_logit_scale();
        let gated = run_hybrid_full_attention_sdpa(
            &self.runtime,
            &self.kernels,
            config,
            &rq,
            &rk,
            &tv,
            &gate,
            kv_state,
        )?;
        let attn_out = self.project(&gated, &head.layer.attention.output_projection)?;
        Ok((attn_out, config))
    }

    fn slice_last_token_pair(
        &self,
        fused: MlxArray,
        attn_out: MlxArray,
        token_count: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        if token_count <= 1 {
            return Ok((fused, attn_out));
        }
        let start = token_count - 1;
        let last_fused = self.runtime.slice(
            &fused,
            &[0, start, 0],
            &[1, token_count, fused.shape()[2]],
            &[1, 1, 1],
        )?;
        let last_attn = self.runtime.slice(
            &attn_out,
            &[0, start, 0],
            &[1, token_count, attn_out.shape()[2]],
            &[1, 1, 1],
        )?;
        Ok((last_fused, last_attn))
    }
}
