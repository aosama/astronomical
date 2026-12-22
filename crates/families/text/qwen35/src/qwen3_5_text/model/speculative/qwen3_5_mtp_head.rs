//! A Qwen 3.5 multi-token-prediction head on the engine: a dense pack's
//! `mtp/` head, or one fused into a mixture-of-experts checkpoint as
//! `language_model.mtp.*`.
//!
//! Given a token and the model's final hidden state at the position before
//! it, the head returns logits for the token after it and its own final
//! hidden state, which stands in for the model's when it drafts one token
//! further. The math follows the head's published reference: the token's
//! embedding and the hidden state are each normalized with their own scale,
//! the embedding comes first in the joined row, one projection brings the
//! joined row back to the hidden width, one pre-norm full-attention layer
//! refines it, and the head's final norm hands it to the model's own output
//! head. The two kinds differ only in how that layer ends: a dense head's
//! SwiGLU MLP, or routed experts held whole plus the shared expert, as the
//! model's own layers route.
//!
//! The hidden state the head reads is the one after the model's final norm;
//! the caller normalizes the model's rows before they arrive
//! (`target_rows_for_head`), while the head's own output is already
//! normalized. Flash-Next's head (`flash_next_mtp_head.rs`) reads residual
//! lanes instead, and shares only the feed-forward over experts held whole.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;
use text_generation::execution_error::TextExecutionError;

use jangtq2_qwen35::configuration::Jangtq2CodebookRotation;

use crate::PerformanceAttribution;
use crate::qwen3_5_core::dense::mlp::Qwen3_5DenseMlpWeights;
use crate::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use crate::qwen3_5_core::model_math::mtp_head_layer_weights::{
    MtpHeadExperts, MtpHeadLayerWeights,
};
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use crate::qwen3_5_text::model::Qwen3_5Model;

use crate::qwen3_5_text::model::mtp_head::{MtpHeadOutput, MtpHeadState};

/// How a Qwen 3.5 head's one layer ends.
pub(in crate::qwen3_5_text::model) enum MtpHeadFeedForward<'weights> {
    /// A dense pack's head: one SwiGLU MLP.
    DenseMlp(&'weights Qwen3_5DenseMlpWeights),
    /// A head fused into a mixture-of-experts checkpoint: the router and
    /// shared expert, and every routed expert held whole.
    WholeExperts {
        feed_forward: &'weights Qwen3_5MoEFeedForwardWeights,
        experts: &'weights MtpHeadExperts,
    },
}

/// The attention half's two results: the residual stream after attention,
/// and its normalized copy that the feed-forward reads.
struct AfterMtpHeadAttention {
    residual_states: MlxArray,
    feed_forward_input: MlxArray,
}

/// A head's routed experts as one page in expert order, so an expert's id
/// is its slot.
fn whole_head_expert_page(
    experts: &MtpHeadExperts,
) -> Result<Qwen3_5PagedExpertWeights, MlxRuntimeError> {
    Ok(Qwen3_5PagedExpertWeights {
        gate_projection: experts.gate_projection.retained_reference()?,
        up_projection: experts.up_projection.retained_reference()?,
        down_projection: experts.down_projection.retained_reference()?,
        gate_activation_rotation: Jangtq2CodebookRotation::NoRotation,
        up_activation_rotation: Jangtq2CodebookRotation::NoRotation,
        down_activation_rotation: Jangtq2CodebookRotation::NoRotation,
        single_expert_views: std::rc::Rc::clone(&experts.single_expert_views),
    })
}

/// One head forward's inputs: `token_indices` (`[1, tokens]` int32), each
/// paired with the normalized hidden state at the position before it
/// (`preceding_hidden_states`, `[1, tokens, hidden]`).
pub(in crate::qwen3_5_text::model) struct MtpHeadInputs<'inputs> {
    pub(in crate::qwen3_5_text::model) token_indices: &'inputs MlxArray,
    pub(in crate::qwen3_5_text::model) preceding_hidden_states: &'inputs MlxArray,
}

impl Qwen3_5Model {
    /// Runs a Qwen 3.5 head over `head_inputs`.
    pub(in crate::qwen3_5_text::model) fn forward_qwen3_5_mtp_head(
        &self,
        layer: &MtpHeadLayerWeights,
        feed_forward: MtpHeadFeedForward<'_>,
        head_inputs: MtpHeadInputs<'_>,
        head_state: &mut MtpHeadState,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpHeadOutput, TextExecutionError> {
        let after_attention = self.forward_mtp_head_through_attention(
            layer,
            head_inputs.token_indices,
            head_inputs.preceding_hidden_states,
            head_state,
        )?;
        let feed_forward_output = match feed_forward {
            MtpHeadFeedForward::DenseMlp(mlp) => {
                self.forward_qwen3_5_dense_mlp(&after_attention.feed_forward_input, mlp)?
            }
            MtpHeadFeedForward::WholeExperts {
                feed_forward,
                experts,
            } => self.forward_whole_head_experts(
                &after_attention.feed_forward_input,
                feed_forward,
                experts,
                performance_attribution,
            )?,
        };
        self.mtp_head_output(layer, &after_attention, &feed_forward_output)
    }

    /// The head's input fusion and the attention half of its layer.
    fn forward_mtp_head_through_attention(
        &self,
        layer: &MtpHeadLayerWeights,
        token_indices: &MlxArray,
        preceding_hidden_states: &MlxArray,
        head_state: &mut MtpHeadState,
    ) -> Result<AfterMtpHeadAttention, TextExecutionError> {
        let fused_states =
            self.fuse_normalized_mtp_head_inputs(layer, token_indices, preceding_hidden_states)?;
        self.forward_mtp_head_attention(layer, &fused_states, token_indices.shape()[1], head_state)
    }

    /// `[embedding norm(embedding), hidden norm(hidden)]`, projected back to
    /// the hidden width.
    fn fuse_normalized_mtp_head_inputs(
        &self,
        layer: &MtpHeadLayerWeights,
        token_indices: &MlxArray,
        preceding_hidden_states: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let epsilon = self.rms_norm_epsilon();
        let embeddings = self.context_free_token_meanings(token_indices)?;
        let normalized_embeddings =
            runtime.rms_norm(&embeddings, &layer.embedding_norm_scale, epsilon)?;
        let normalized_hidden_states = runtime.astype(
            &runtime.rms_norm(preceding_hidden_states, &layer.hidden_norm_scale, epsilon)?,
            normalized_embeddings.dtype(),
        )?;
        let joined_rows =
            runtime.concatenate_axis(&[&normalized_embeddings, &normalized_hidden_states], -1)?;
        self.quantized_linear(&joined_rows, &layer.fusion_projection)
    }

    /// The attention half of the head's one pre-norm decoder layer. Its
    /// attention keeps its own keys and values, at positions that count the
    /// head's own rows; RoPE depends only on the distance between rows, so
    /// that matches the reference's absolute positions.
    fn forward_mtp_head_attention(
        &self,
        layer: &MtpHeadLayerWeights,
        fused_states: &MlxArray,
        token_count: i32,
        head_state: &mut MtpHeadState,
    ) -> Result<AfterMtpHeadAttention, TextExecutionError> {
        let runtime = &self.runtime;
        let epsilon = self.rms_norm_epsilon();
        let attention_input =
            runtime.rms_norm(fused_states, &layer.input_normalization_weight, epsilon)?;
        let rope_offset_tokens = head_state.row_count();
        let attention_output = self.forward_full_attention(
            &attention_input,
            token_count,
            rope_offset_tokens,
            &layer.attention,
            &mut head_state.key_value_state,
            None,
        )?;
        // Attention has recorded every kept row into `head_state`; the rest of
        // the single-layer head is purely row-wise and callers only consume the
        // final row.
        let (last_fused_states, last_attention_output) = if token_count > 1 {
            let last_row_index = token_count - 1;
            (
                runtime.slice(
                    fused_states,
                    &[0, last_row_index, 0],
                    &[1, token_count, fused_states.shape()[2]],
                    &[1, 1, 1],
                )?,
                runtime.slice(
                    &attention_output,
                    &[0, last_row_index, 0],
                    &[1, token_count, attention_output.shape()[2]],
                    &[1, 1, 1],
                )?,
            )
        } else {
            (fused_states.retain()?, attention_output)
        };
        let residual_states = runtime.add(&last_fused_states, &last_attention_output)?;
        let feed_forward_input = runtime.rms_norm(
            &residual_states,
            &layer.post_attention_normalization_weight,
            epsilon,
        )?;
        Ok(AfterMtpHeadAttention {
            residual_states,
            feed_forward_input,
        })
    }

    /// The feed-forward's output joins the residual stream, then the head's
    /// final norm and the model's own output head give float32 logits and
    /// the normalized state that stands in for the model's one draft
    /// further.
    fn mtp_head_output(
        &self,
        layer: &MtpHeadLayerWeights,
        after_attention: &AfterMtpHeadAttention,
        feed_forward_output: &MlxArray,
    ) -> Result<MtpHeadOutput, TextExecutionError> {
        let refined_states = self
            .runtime
            .add(&after_attention.residual_states, feed_forward_output)?;
        let normalized_states = self.runtime.rms_norm(
            &refined_states,
            &layer.final_norm_scale,
            self.rms_norm_epsilon(),
        )?;
        let (logits, candidate_token_ids) = self.draft_logits_and_candidates(&normalized_states)?;
        Ok(MtpHeadOutput {
            logits,
            candidate_token_ids,
            states: normalized_states,
        })
    }

    /// A head layer's feed-forward over experts it holds whole: the router
    /// picks each row's experts, the streaming engine's routed arithmetic
    /// sums the chosen rows by their scores over one page of every expert,
    /// with no route readback and no storage read, and the gated shared
    /// expert joins them.
    pub(in crate::qwen3_5_text::model) fn forward_whole_head_experts(
        &self,
        feed_forward_input: &MlxArray,
        feed_forward: &Qwen3_5MoEFeedForwardWeights,
        experts: &MtpHeadExperts,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let head_page = whole_head_expert_page(experts)?;
        if let Some(fused_kernels) = self.optional_accelerators.fused_moe_decode_kernels.as_ref()
            && let Some(single_views) = head_page.retained_single_expert_views(&self.runtime)?
            && let Some(fused_output) = fused_kernels.forward_resident_layer(
                &self.runtime,
                feed_forward_input,
                feed_forward,
                single_views,
                self.config.expert_count() as i32,
                self.config.experts_per_token() as i32,
                self.config.normalizes_top_k_probabilities(),
            )?
        {
            return Ok(fused_output.output);
        }
        let (selected_expert_ids, selected_scores) =
            self.routed_expert_selection(feed_forward_input, feed_forward)?;
        let routed_output = self.forward_moe_with_streamed_weights(
            feed_forward_input,
            &head_page,
            &selected_expert_ids,
            &selected_scores,
            performance_attribution,
        )?;
        self.combine_paged_sparse_and_shared_outputs(
            feed_forward_input,
            feed_forward,
            &routed_output,
            false,
        )
    }

    fn rms_norm_epsilon(&self) -> f32 {
        f32::from_bits(self.config.rms_norm_epsilon_bits())
    }
}
