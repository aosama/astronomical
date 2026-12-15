//! One Flash-Next decoder layer on the engine.
//!
//! The layer carries several residual lanes. The n-gram layer adds its
//! table rows first; then each block (attention, then the routed experts)
//! reads the lanes through its hyper-connection and writes its output back
//! to every lane. The attention and expert computations themselves are the
//! Qwen 3.5 ones, so experts stream through the same pager and
//! `astro_expert_cache` as any other model.

use mlx_bridge::MlxArray;
use text_generation::execution_error::{TextExecutionError, invalid_request_decoder_state};

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights, Qwen3_5DecoderLayerWeights,
};
use crate::qwen3_5_text::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::model::streaming_model::Qwen3_5TextModel;
use crate::qwen4_exp::layer_weights::FlashNextLayerWeights;
use crate::qwen4_exp::request_state::Qwen4ExpRequestState;
use crate::{AstroDecoderStateCacheState, PerformanceAttribution};
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;

/// Where one layer forward runs and what it reads beyond its lanes.
pub struct LaneMixingLayerInputs<'forward> {
    pub token_count: i32,
    pub rope_offset_tokens: i32,
    pub layer_index: usize,
    pub paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
    pub request_state: Option<&'forward mut Qwen4ExpRequestState>,
    /// Captures a linear-attention layer's state at the row boundaries it
    /// names, so a drafted block can be rewound to its kept rows.
    pub boundary_checkpoint_collector:
        Option<&'forward mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
}

impl Qwen3_5TextModel {
    /// `lanes` after one Flash-Next decoder layer.
    pub fn forward_flash_next_decoder_layer(
        &self,
        lanes: &MlxArray,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        inputs: LaneMixingLayerInputs<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = inputs.token_count;
        let layer_index = inputs.layer_index;
        let paged_execution_mode = inputs.paged_execution_mode;
        let feed_forward_read = self.prepare_flash_next_feed_forward_read(
            lanes,
            decoder_layer_weights,
            flash_next,
            layer_model_state,
            inputs,
            performance_attribution,
        )?;
        self.forward_flash_next_layer_feed_forward(
            &feed_forward_read,
            decoder_layer_weights,
            layer_index,
            token_count,
            paged_execution_mode,
            performance_attribution,
        )
    }

    /// Runs the routed MoE feed-forward block on `feed_forward_read.block_input`
    /// and writes the result back to all residual lanes.
    pub(super) fn forward_flash_next_layer_feed_forward(
        &self,
        feed_forward_read: &crate::qwen4_exp::hyper_connection::LaneRead,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        layer_index: usize,
        token_count: i32,
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(expert_weights) =
            &decoder_layer_weights.mlp_weights
        else {
            return Err(TextExecutionError::InvalidInput {
                description: "every Flash-Next layer routes to experts",
            });
        };
        let expert_pager =
            self.expert_pager
                .as_ref()
                .ok_or_else(|| TextExecutionError::MissingTensor {
                    tensor_name: "sparse model expert pager".to_owned(),
                })?;
        let feed_forward_output = self.forward_qwen3_5_moe(
            &feed_forward_read.block_input,
            expert_weights,
            expert_pager,
            layer_index,
            token_count != 1,
            paged_execution_mode,
            performance_attribution,
        )?;
        self.write_back_to_lanes(&feed_forward_output, feed_forward_read)
    }

    /// Runs only the attention + lane-mixing half of one Flash-Next decoder
    /// layer, stopping at the normalized MoE input before routing executes.
    pub(super) fn forward_flash_next_decoder_layer_attention_half(
        &self,
        lanes: &MlxArray,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        inputs: LaneMixingLayerInputs<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let feed_forward_read = self.prepare_flash_next_feed_forward_read(
            lanes,
            decoder_layer_weights,
            flash_next,
            layer_model_state,
            inputs,
            performance_attribution,
        )?;
        Ok(feed_forward_read.block_input)
    }

    fn prepare_flash_next_feed_forward_read(
        &self,
        lanes: &MlxArray,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        mut inputs: LaneMixingLayerInputs<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<crate::qwen4_exp::hyper_connection::LaneRead, TextExecutionError> {
        let architecture =
            self.config
                .qwen4_exp_architecture()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "a lane-mixing layer needs the Flash-Next architecture",
                })?;
        let request_state =
            inputs
                .request_state
                .take()
                .ok_or(TextExecutionError::InvalidInput {
                    description: "a Flash-Next layer needs the request's Flash-Next state",
                })?;
        let lane_connections = &flash_next.lane_connections;
        let lanes = match &flash_next.ngram_layer {
            Some(ngram_layer) => self.add_ngram_contribution(
                lanes,
                ngram_layer,
                request_state,
                &architecture,
                inputs.boundary_checkpoint_collector.as_deref_mut(),
            )?,
            None => lanes.retain()?,
        };
        let attention_read = self.read_lanes_for_block(
            &lanes,
            &decoder_layer_weights.input_normalization_weight,
            &lane_connections.attention,
            &architecture,
        )?;
        // DFlash `target_layer_ids` name 0-based HF layer outputs (`after layer L`).
        // On Flash-Next (Qwen 4), layer `L` outputs a 4-lane residual; the next
        // layer (`L + 1`)'s attention hyper-connection mixes those lanes into the
        // single-stream `[1, rows, hidden_size]` state that SGLang captures
        // (`qwen4_exp.py`, PR #55681). Measured on Qwen4-35B-A3B-Dflash2 GSM8K:
        // capturing at `L + 1` yields AL=6.33 vs AL=3.05 at `L`.
        if let Some(preceding_layer_index) = inputs.layer_index.checked_sub(1) {
            self.paged_forward_missing_route_collector
                .draft_tap_capture
                .keep_layer_rows(
                    preceding_layer_index,
                    inputs.rope_offset_tokens,
                    &attention_read.block_input,
                );
        }
        let attention_output = self.lane_mixing_attention(
            &attention_read.block_input,
            decoder_layer_weights,
            flash_next,
            layer_model_state,
            &mut inputs,
            request_state,
            &architecture,
            performance_attribution,
        )?;
        self.read_lanes_for_block_after_write_back(
            &attention_output,
            &attention_read,
            &decoder_layer_weights.post_attention_normalization_weight,
            &lane_connections.feed_forward,
            &architecture,
        )
    }

    /// The layer's attention over the block input: Gated DeltaNet, or full
    /// attention with the sparse-attention indexer.
    #[allow(clippy::too_many_arguments)]
    fn lane_mixing_attention(
        &self,
        block_input: &MlxArray,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        inputs: &mut LaneMixingLayerInputs<'_>,
        request_state: &mut Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        match (&decoder_layer_weights.attention_weights, layer_model_state) {
            (
                Qwen3_5AttentionWeights::Linear(linear_attention_weights),
                AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                },
            ) => self.forward_linear_attention(
                block_input,
                inputs.token_count,
                inputs.layer_index,
                linear_attention_weights,
                convolution,
                recurrent,
                inputs.boundary_checkpoint_collector.as_deref_mut(),
                performance_attribution,
            ),
            (
                Qwen3_5AttentionWeights::Full(full_attention_weights),
                AstroDecoderStateCacheState::AppendOnlyAttention { attention },
            ) => {
                let offloaded_session = request_state.offloaded_sparse_kv.clone();
                let retain_tail_for_rewind = request_state.retain_drafted_inputs_for_rewind;
                let indexer_state = request_state
                    .indexer_by_layer
                    .get_mut(inputs.layer_index)
                    .ok_or(invalid_request_decoder_state(
                        inputs.layer_index,
                        "the Flash-Next request state has no slot for this layer",
                    ))?;
                let indexer = flash_next.sparse_attention_indexer.as_ref().ok_or(
                    TextExecutionError::MissingTensor {
                        tensor_name: "self_attn.indexer.index_qk_proj".to_owned(),
                    },
                )?;
                let prefill_tail_warmup = request_state.prefill_tail_warmup.as_mut();
                self.forward_sparse_full_attention_with_warmup(
                    inputs.layer_index,
                    block_input,
                    inputs.token_count,
                    inputs.rope_offset_tokens,
                    full_attention_weights,
                    indexer,
                    attention,
                    indexer_state,
                    architecture,
                    offloaded_session.as_ref(),
                    prefill_tail_warmup,
                    crate::qwen4_exp::sparse_attention::SparseAttentionIndexerForwardOptions {
                        layer_index: inputs.layer_index,
                        retain_tail_for_rewind,
                        boundary_checkpoint_collector: inputs
                            .boundary_checkpoint_collector
                            .as_deref_mut(),
                    },
                )
            }
            _ => Err(invalid_request_decoder_state(
                inputs.layer_index,
                "decoder state attention family does not match the bound layer weights",
            )),
        }
    }
}
