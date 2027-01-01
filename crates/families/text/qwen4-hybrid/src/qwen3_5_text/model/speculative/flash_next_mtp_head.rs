//! Flash-Next's multi-token-prediction head on the engine.
//!
//! Given a token and the target's residual lanes at the position before it,
//! the head returns logits for the token after it and its own lanes, which
//! stand in for the target's when it drafts one token further. It keeps its
//! own attention keys and values and its own indexer keys, in positions that
//! count the head's own rows.
//!
//! Its experts stay in memory whole, so a draft step waits for no storage
//! read and no route readback: the routed arithmetic is the streaming
//! engine's own, over one page that holds every expert
//! (`qwen3_5_mtp_head.rs`).

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights,
};
use crate::qwen3_5_core::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use crate::qwen3_5_core::model_math::mtp_head_layer_weights::MtpHeadExperts;
use crate::qwen3_5_text::PerformanceAttribution;
use crate::qwen3_5_text::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen4_exp::hyper_connection::LaneRead;
use crate::qwen4_exp::mtp_head_weights::FlashNextMtpHeadWeights;
use runtime_integration::MlxRuntimeError;

use crate::qwen3_5_text::model::mtp_head::{MtpHeadOutput, MtpHeadState};

impl Qwen3_5Model {
    /// Runs Flash-Next's head over `token_indices`, each paired with the
    /// target's lanes at the position before it (`preceding_lanes`,
    /// `[1, tokens, lanes * hidden]`).
    pub(in crate::qwen3_5_text::model) fn forward_flash_next_mtp_head(
        &self,
        head: &FlashNextMtpHeadWeights,
        token_indices: &MlxArray,
        preceding_lanes: &MlxArray,
        head_state: &mut MtpHeadState,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MtpHeadOutput, TextExecutionError> {
        let architecture = self.config.qwen4_exp_architecture().ok_or(
            TextExecutionError::InvalidInput {
                description: "Flash-Next's multi-token-prediction head needs a Flash-Next model",
            },
        )?;
        let token_count = token_indices.shape()[1];
        let fused_lanes =
            self.fuse_mtp_head_inputs(head, token_indices, preceding_lanes, &architecture)?;
        let lanes = self.forward_mtp_head_layer(
            head,
            &fused_lanes,
            token_count,
            head_state,
            &architecture,
            performance_attribution,
        )?;
        let (mixed, _) = self.flash_next().read_lanes(
            &lanes,
            &head.final_norm_scale,
            &head.final_mixer,
            &architecture,
        )?;
        let (logits, candidate_token_ids) = self.draft_logits_and_candidates(&mixed)?;
        Ok(MtpHeadOutput {
            logits,
            candidate_token_ids,
            states: lanes,
        })
    }

    /// The head's first lanes: the projected embedding of each token added
    /// to every projected lane. The lanes are normalized together, as one
    /// vector, and projected one by one.
    fn fuse_mtp_head_inputs(
        &self,
        head: &FlashNextMtpHeadWeights,
        token_indices: &MlxArray,
        preceding_lanes: &MlxArray,
        architecture: &Qwen4ExpArchitecture,
    ) -> Result<MlxArray, TextExecutionError> {
        let runtime = &self.runtime;
        let hidden_size = self.config.hidden_size() as i32;
        let lane_count = architecture.residual_lane_count as i32;
        let epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let token_count = token_indices.shape()[1];
        let embeddings = self.context_free_token_meanings(token_indices)?;
        let projected_embeddings = self.quantized_linear(
            &self.flash_next().grouped_rms_norm_or_composed(
                &embeddings,
                &head.embedding_norm_scale,
                hidden_size,
                epsilon,
            )?,
            &head.embedding_projection,
        )?;
        let normalized_lanes = self.flash_next().grouped_rms_norm_or_composed(
            preceding_lanes,
            &head.lane_norm_scale,
            hidden_size * lane_count,
            epsilon,
        )?;
        let projected_lanes = self.quantized_linear(
            &runtime.reshape(
                &normalized_lanes,
                &[1, token_count, lane_count, hidden_size],
            )?,
            &head.lane_projection,
        )?;
        let fused = runtime.add(
            &runtime.expand_dims(&projected_embeddings, -2)?,
            &runtime.astype(&projected_lanes, projected_embeddings.dtype())?,
        )?;
        Ok(runtime.reshape(&fused, &[1, token_count, lane_count * hidden_size])?)
    }

    /// The head's decoder layer: attention, then routed experts, each read
    /// from and written back to the lanes.
    fn forward_mtp_head_layer(
        &self,
        head: &FlashNextMtpHeadWeights,
        lanes: &MlxArray,
        token_count: i32,
        head_state: &mut MtpHeadState,
        architecture: &Qwen4ExpArchitecture,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let layer = &head.layer;
        let (
            Some(flash_next),
            Qwen3_5AttentionWeights::Full(attention_weights),
            Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(expert_weights),
        ) = (
            crate::qwen4_exp::layer_weights::flash_next_layer_weights(layer),
            &layer.attention_weights,
            &layer.mlp_weights,
        )
        else {
            return Err(TextExecutionError::InvalidInput {
                description: "the head's layer is a Flash-Next full-attention layer with experts",
            });
        };
        let indexer = flash_next.sparse_attention_indexer.as_ref().ok_or(
            TextExecutionError::MissingTensor {
                tensor_name: "mtp.layers.0.self_attn.indexer.index_qk_proj".to_owned(),
            },
        )?;
        let attention_read = self.flash_next().read_lanes_for_block(
            lanes,
            &layer.input_normalization_weight,
            &flash_next.lane_connections.attention,
            architecture,
        )?;
        let rope_offset_tokens = head_state.row_count();
        let attention_output = self.flash_next().forward_sparse_full_attention(
            &attention_read.block_input,
            token_count,
            rope_offset_tokens,
            attention_weights,
            indexer,
            &mut head_state.key_value_state,
            &mut head_state.indexer_state,
            architecture,
            crate::qwen4_exp::sparse_attention::SparseAttentionIndexerForwardOptions::plain(0),
        )?;
        // Attention has already recorded every kept row into `head_state`. The
        // remaining single-layer head math (MoE, write-back, final mixer, draft
        // logits) is purely row-wise and callers only consume the last row.
        let (last_attention_output, last_attention_read) =
            self.slice_attention_to_last_row(&attention_output, attention_read, token_count)?;
        let expert_read = self.flash_next().read_lanes_for_block_after_write_back(
            &last_attention_output,
            &last_attention_read,
            &layer.post_attention_normalization_weight,
            &flash_next.lane_connections.feed_forward,
            architecture,
        )?;
        let expert_output = self.forward_whole_head_experts(
            &expert_read.block_input,
            expert_weights,
            &head.experts,
            performance_attribution,
        )?;
        self.flash_next()
            .write_back_to_lanes(&expert_output, &expert_read)
    }

    /// A Flash-Next head layer's feed-forward over experts it holds whole.
    fn forward_whole_head_experts(
        &self,
        feed_forward_input: &MlxArray,
        feed_forward: &Qwen3_5MoEFeedForwardWeights,
        experts: &MtpHeadExperts,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let head_page = whole_head_expert_page(experts)?;
        if let Some(fused_kernels) = self.optional_accelerators.fused_moe_decode_kernels.as_ref()
            && let Some(single_views) = head_page.retained_single_expert_views(&self.runtime)?
            && let Some(fused_output) = fused_kernels.forward_qwen_resident_layer(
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

    /// Slices the post-attention tensors down to the final row when more than
    /// one kept token was folded through attention, avoiding wasted MoE and
    /// output-head compute on earlier rows whose outputs are discarded.
    fn slice_attention_to_last_row(
        &self,
        attention_output: &MlxArray,
        attention_read: LaneRead,
        token_count: i32,
    ) -> Result<(MlxArray, LaneRead), TextExecutionError> {
        if token_count <= 1 {
            return Ok((attention_output.retain()?, attention_read));
        }
        let runtime = &self.runtime;
        let last_row_index = token_count - 1;
        let last_attention_output = runtime.slice(
            attention_output,
            &[0, last_row_index, 0],
            &[1, token_count, attention_output.shape()[2]],
            &[1, 1, 1],
        )?;
        let last_lanes = runtime.slice(
            &attention_read.lanes,
            &[0, last_row_index, 0],
            &[1, token_count, attention_read.lanes.shape()[2]],
            &[1, 1, 1],
        )?;
        let last_write_back_weights = runtime.slice(
            &attention_read.write_back_weights,
            &[0, last_row_index, 0],
            &[1, token_count, attention_read.write_back_weights.shape()[2]],
            &[1, 1, 1],
        )?;
        Ok((
            last_attention_output.retain()?,
            LaneRead {
                block_input: last_attention_output,
                lanes: last_lanes,
                write_back_weights: last_write_back_weights,
                pre_prepared_ane_tiles: None,
            },
        ))
    }
}

fn whole_head_expert_page(
    experts: &MtpHeadExperts,
) -> Result<Qwen3_5PagedExpertWeights, MlxRuntimeError> {
    Ok(Qwen3_5PagedExpertWeights {
        gate_projection: experts.gate_projection.retained_reference()?,
        up_projection: experts.up_projection.retained_reference()?,
        down_projection: experts.down_projection.retained_reference()?,
        single_expert_views: std::rc::Rc::clone(&experts.single_expert_views),
    })
}
