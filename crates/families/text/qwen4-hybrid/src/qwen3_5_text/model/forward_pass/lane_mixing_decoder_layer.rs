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

use crate::qwen3_5_text::Qwen4ExpModelBaseExt as _;

use crate::qwen3_5_core::configuration::Qwen4ExpArchitecture;
use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    InFlightAneOverlapJob, PrePreparedAneInputTiles,
};
use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5DecoderFeedForwardWeights, Qwen3_5DecoderLayerWeights,
};
use crate::qwen3_5_text::Qwen3_5MoEPagedExecutionMode;
use crate::qwen3_5_text::model::streaming_model::Qwen3_5TextModel;
use crate::qwen3_5_text::{AstroDecoderStateCacheState, PerformanceAttribution};
use crate::qwen4_exp::hyper_connection::LaneRead;
use crate::qwen4_exp::layer_weights::FlashNextLayerWeights;
use crate::qwen4_exp::request_state::Qwen4ExpRequestState;
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;

/// Deferred end-of-layer MoE residual write-back carried across a decoder
/// layer boundary so the next layer's attention hyper-connection folds
/// `lanes + block_output * write_back_weights` into `hc_prefill_write_norm` or
/// `hc_decode_write_norm_down` instead of running a standalone
/// `lane_mixing_write_back` launch (#3175, #3708). Drops the dead MoE
/// `block_input` immediately so only `(block_output, lanes, write_back_weights)`
/// stay alive across the layer boundary.
pub struct OwnedPendingLaneWriteBack {
    pub block_output: MlxArray,
    pub lanes: MlxArray,
    pub write_back_weights: MlxArray,
}

impl OwnedPendingLaneWriteBack {
    pub fn from_lane_read(block_output: MlxArray, lane_read: LaneRead) -> Self {
        Self {
            block_output,
            lanes: lane_read.lanes,
            write_back_weights: lane_read.write_back_weights,
        }
    }

    pub fn retained(&self) -> Result<Self, runtime_integration::MlxRuntimeError> {
        Ok(Self {
            block_output: self.block_output.retain()?,
            lanes: self.lanes.retain()?,
            write_back_weights: self.write_back_weights.retain()?,
        })
    }

    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        u64::try_from(self.block_output.byte_count())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(self.lanes.byte_count()).unwrap_or(u64::MAX))
            .saturating_add(u64::try_from(self.write_back_weights.byte_count()).unwrap_or(u64::MAX))
    }
}

/// Multi-lane residual state carried between Flash-Next decoder layers: either
/// already materialized as `lanes`, or holding an unapplied end-of-layer
/// write-back without keeping stale `lanes` or dead `block_input` alive (#3175, #3708).
pub enum FlashNextLaneState {
    Materialized(MlxArray),
    PendingWriteBack(OwnedPendingLaneWriteBack),
}

impl FlashNextLaneState {
    /// Materializes any deferred write-back into `lanes`, returning the array directly
    /// if already materialized.
    pub fn into_materialized(
        self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
    ) -> Result<MlxArray, TextExecutionError> {
        match self {
            Self::Materialized(lanes) => Ok(lanes),
            Self::PendingWriteBack(pending) => model.flash_next().write_back_lanes_direct(
                &pending.block_output,
                &pending.lanes,
                &pending.write_back_weights,
            ),
        }
    }

    /// Reads the attention block input from `self`, folding any deferred
    /// write-back straight into `read_lanes_for_block_after_deferred_write_back`.
    pub fn read_lanes_for_block(
        self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        norm_weight: &MlxArray,
        connection: &crate::qwen4_exp::hyper_connection::HyperConnectionWeights,
        architecture: &Qwen4ExpArchitecture,
        ane_spec: Option<
            crate::qwen3_5_core::model::attention::mixer_out_engine::AneTileEmissionSpec,
        >,
    ) -> Result<LaneRead, TextExecutionError> {
        match self {
            Self::PendingWriteBack(deferred) => model
                .flash_next()
                .read_lanes_for_block_after_deferred_write_back_with_ane_tiles(
                    &deferred.block_output,
                    &deferred.lanes,
                    &deferred.write_back_weights,
                    norm_weight,
                    connection,
                    architecture,
                    ane_spec,
                ),
            Self::Materialized(lanes) => model.flash_next().read_lanes_for_block_with_ane_tiles(
                &lanes,
                norm_weight,
                connection,
                architecture,
                ane_spec,
            ),
        }
    }

    pub fn retained(&self) -> Result<Self, runtime_integration::MlxRuntimeError> {
        match self {
            Self::Materialized(lanes) => Ok(Self::Materialized(lanes.retain()?)),
            Self::PendingWriteBack(pending) => Ok(Self::PendingWriteBack(pending.retained()?)),
        }
    }

    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        match self {
            Self::Materialized(lanes) => u64::try_from(lanes.byte_count()).unwrap_or(u64::MAX),
            Self::PendingWriteBack(pending) => pending.payload_byte_count(),
        }
    }

    /// Terminal output array for pacing `previous_layer_output`: `lanes` when
    /// materialized, or `block_output` (downstream of MoE and the layer's HC
    /// norms) when deferred.
    #[must_use]
    pub fn primary_evaluation_root(&self) -> &MlxArray {
        match self {
            Self::Materialized(lanes) => lanes,
            Self::PendingWriteBack(pending) => &pending.block_output,
        }
    }

    /// Additional arrays not reachable from `primary_evaluation_root` that must
    /// still be evaluated when submitting a deferred layer boundary so prior
    /// layer working buffers are freed immediately.
    #[must_use]
    pub fn extra_evaluation_roots(&self) -> Vec<&MlxArray> {
        match self {
            Self::Materialized(_) => Vec::new(),
            Self::PendingWriteBack(pending) => vec![&pending.lanes, &pending.write_back_weights],
        }
    }

    #[must_use]
    pub fn materialized_ref(&self) -> Option<&MlxArray> {
        match self {
            Self::Materialized(lanes) => Some(lanes),
            Self::PendingWriteBack(_) => None,
        }
    }
}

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
    /// True only when early post-tap `async_eval_arrays` is sound (configured
    /// lazy group without an open `InGraphRouteLookup` CPU-stream window or
    /// `PromptLayer` per-layer memory pacing).
    pub allow_early_tap_overlap: bool,
}

pub(in crate::qwen3_5_text::model) struct FlashNextLayerStep<'step> {
    pub decoder_layer_weights: &'step Qwen3_5DecoderLayerWeights,
    pub flash_next: &'step FlashNextLayerWeights,
    pub layer_model_state: &'step mut AstroDecoderStateCacheState,
    pub inputs: LaneMixingLayerInputs<'step>,
    pub performance_attribution: &'step mut PerformanceAttribution,
}

impl Qwen3_5TextModel {
    /// Whether layer `layer_index` should leave its MoE write-back deferred
    /// for layer `layer_index + 1` to fold into `hc_prefill_write_norm` or
    /// `hc_decode_write_norm_down`: true for every Flash-Next interior boundary
    /// except immediately before the n-gram layer, which adds into materialized
    /// lanes before attention normalization (#3708).
    #[must_use]
    pub(in crate::qwen3_5_text::model) fn should_defer_flash_next_write_back(
        &self,
        layer_index: usize,
        decoder_layer_count: usize,
    ) -> bool {
        let ngram_layer_index = self
            .config
            .qwen4_exp_architecture()
            .map(|architecture| architecture.ngram_layer_index as usize);
        let next_layer_has_ngram = self
            .weights
            .decoder_layer_weights
            .get(layer_index + 1)
            .and_then(crate::qwen4_exp::layer_weights::flash_next_layer_weights)
            .is_some_and(|flash_next| flash_next.ngram_layer.is_some());
        should_defer_flash_next_write_back_for_boundary(
            layer_index,
            decoder_layer_count,
            ngram_layer_index,
            next_layer_has_ngram,
        )
    }

    /// Runs one layer-major prefill span through `decoder_layer_weights`,
    /// preserving `FlashNextLaneState::PendingWriteBack` across interior
    /// Flash-Next boundaries so the next layer fuses write-back into
    /// `hc_prefill_write_norm` (#3708).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn forward_layer_major_span_lane_state(
        &self,
        span_input: FlashNextLaneState,
        token_count: i32,
        rope_offset_tokens: i32,
        layer_index: usize,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        qwen4_exp_state: Option<&mut Qwen4ExpRequestState>,
        boundary_checkpoint_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<FlashNextLaneState, TextExecutionError> {
        if let Some(flash_next) =
            crate::qwen4_exp::layer_weights::flash_next_layer_weights(decoder_layer_weights)
        {
            let deferred = self.forward_flash_next_decoder_layer_deferring_write_back(
                span_input,
                FlashNextLayerStep {
                    decoder_layer_weights,
                    flash_next,
                    layer_model_state,
                    inputs: LaneMixingLayerInputs {
                        token_count,
                        rope_offset_tokens,
                        layer_index,
                        paged_execution_mode: Qwen3_5MoEPagedExecutionMode::ProductionDefault,
                        request_state: qwen4_exp_state,
                        boundary_checkpoint_collector,
                        allow_early_tap_overlap: false,
                    },
                    performance_attribution,
                },
            )?;
            let pending = FlashNextLaneState::PendingWriteBack(deferred);
            return if self
                .should_defer_flash_next_write_back(layer_index, self.config.layer_count() as usize)
            {
                Ok(pending)
            } else {
                Ok(FlashNextLaneState::Materialized(
                    pending.into_materialized(self)?,
                ))
            };
        }
        let materialized_input = span_input.into_materialized(self)?;
        let updated = self.forward_decoder_layer(
            &materialized_input,
            token_count,
            rope_offset_tokens,
            layer_index,
            decoder_layer_weights,
            layer_model_state,
            None,
            boundary_checkpoint_collector,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            qwen4_exp_state,
            performance_attribution,
        )?;
        Ok(FlashNextLaneState::Materialized(updated))
    }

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
        let pending = self.forward_flash_next_decoder_layer_deferring_write_back(
            FlashNextLaneState::Materialized(lanes.retain()?),
            FlashNextLayerStep {
                decoder_layer_weights,
                flash_next,
                layer_model_state,
                inputs,
                performance_attribution,
            },
        )?;
        FlashNextLaneState::PendingWriteBack(pending).into_materialized(self)
    }

    /// Runs one Flash-Next decoder layer while folding an incoming
    /// `FlashNextLaneState::PendingWriteBack` from the previous layer's MoE output
    /// into this layer's attention hyper-connection and returning this layer's MoE
    /// write-back deferred for the next layer (#3175).
    pub(in crate::qwen3_5_text::model) fn forward_flash_next_decoder_layer_deferring_write_back(
        &self,
        lane_state: FlashNextLaneState,
        step: FlashNextLayerStep<'_>,
    ) -> Result<OwnedPendingLaneWriteBack, TextExecutionError> {
        let token_count = step.inputs.token_count;
        let layer_index = step.inputs.layer_index;
        let paged_execution_mode = step.inputs.paged_execution_mode;
        let decoder_layer_weights = step.decoder_layer_weights;
        let feed_forward_read = self.prepare_flash_next_feed_forward_read(
            lane_state,
            decoder_layer_weights,
            step.flash_next,
            step.layer_model_state,
            step.inputs,
            step.performance_attribution,
        )?;
        self.forward_flash_next_layer_feed_forward_deferring_write_back(
            feed_forward_read,
            decoder_layer_weights,
            layer_index,
            token_count,
            paged_execution_mode,
            step.performance_attribution,
        )
    }

    /// Runs the routed MoE feed-forward block on `feed_forward_read.block_input`
    /// and returns its output paired with `feed_forward_read` so the caller can
    /// fold the write-back into the next layer's hyper-connection (#3175).
    pub(in crate::qwen3_5_text::model) fn forward_flash_next_layer_feed_forward_deferring_write_back(
        &self,
        feed_forward_read: LaneRead,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        layer_index: usize,
        token_count: i32,
        paged_execution_mode: Qwen3_5MoEPagedExecutionMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<OwnedPendingLaneWriteBack, TextExecutionError> {
        let Qwen3_5DecoderFeedForwardWeights::MixtureOfExperts(expert_weights) =
            &decoder_layer_weights.mlp_weights;
        let expert_pager =
            self.expert_pager
                .as_ref()
                .ok_or_else(|| TextExecutionError::MissingTensor {
                    tensor_name: "sparse model expert pager".to_owned(),
                })?;
        let feed_forward_output = self.forward_qwen3_5_moe_with_ane_tiles(
            &feed_forward_read.block_input,
            expert_weights,
            expert_pager,
            layer_index,
            token_count != 1,
            paged_execution_mode,
            feed_forward_read.pre_prepared_ane_tiles.as_ref(),
            performance_attribution,
        )?;
        Ok(OwnedPendingLaneWriteBack::from_lane_read(
            feed_forward_output,
            feed_forward_read,
        ))
    }

    /// Runs only the attention + lane-mixing half of one Flash-Next decoder
    /// layer, stopping at the normalized MoE input before routing executes.
    pub(in crate::qwen3_5_text::model) fn forward_flash_next_decoder_layer_attention_half(
        &self,
        lanes: &MlxArray,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        inputs: LaneMixingLayerInputs<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let feed_forward_read = self.prepare_flash_next_feed_forward_read(
            FlashNextLaneState::Materialized(lanes.retain()?),
            decoder_layer_weights,
            flash_next,
            layer_model_state,
            inputs,
            performance_attribution,
        )?;
        Ok(feed_forward_read.block_input)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn prepare_flash_next_feed_forward_read(
        &self,
        lane_state: FlashNextLaneState,
        layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next_weights: &FlashNextLayerWeights,
        cache_state: &mut AstroDecoderStateCacheState,
        layer_inputs: LaneMixingLayerInputs<'_>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<LaneRead, TextExecutionError> {
        self.prepare_flash_next_feed_forward_read_with_pre_dispatched_attention(
            lane_state,
            None,
            layer_weights,
            flash_next_weights,
            cache_state,
            layer_inputs,
            attribution,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn prepare_flash_next_feed_forward_read_with_pre_dispatched_attention(
        &self,
        lane_state: FlashNextLaneState,
        pre_dispatched_attention: Option<(
            LaneRead,
            crate::qwen3_5_core::model::attention::mixer_out_engine::InFlightAneOverlapJob,
        )>,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        layer_model_state: &mut AstroDecoderStateCacheState,
        mut inputs: LaneMixingLayerInputs<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<LaneRead, TextExecutionError> {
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
        let (attention_read, pre_dispatched_job) = self.resolve_attention_read_for_layer(
            lane_state,
            pre_dispatched_attention,
            decoder_layer_weights,
            flash_next,
            request_state,
            &architecture,
            &mut inputs,
        )?;
        // Multi-lane capture indices map directly to this layer's attention
        // hyper-connection single-stream output (`attention_read.block_input`):
        // SGLang (`dflash_config`) shifts post-layer `L` to `L + 1`, while vLLM
        // Speculators (`speculators_config`, `aux_hidden_state = "hc_mix"`)
        // indexes `layer_index` directly (`vllm/models/qwen4_exp/nvidia/model.py`).
        let capture = &self.paged_forward_missing_route_collector.draft_tap_capture;
        if inputs.allow_early_tap_overlap {
            let _ = capture.keep_layer_rows_and_overlap_taps(
                &self.runtime,
                inputs.layer_index,
                inputs.rope_offset_tokens,
                &attention_read.block_input,
            );
        } else {
            capture.keep_layer_rows(
                &self.runtime,
                inputs.layer_index,
                inputs.rope_offset_tokens,
                &attention_read.block_input,
            );
        }
        let attention_output = self.lane_mixing_attention(
            &attention_read.block_input,
            attention_read.pre_prepared_ane_tiles.as_ref(),
            pre_dispatched_job,
            decoder_layer_weights,
            flash_next,
            layer_model_state,
            &mut inputs,
            request_state,
            &architecture,
            performance_attribution,
        )?;
        let ffn_ane_spec = self
            .optional_accelerators
            .shared_expert_overlap_engine
            .as_deref()
            .and_then(|engine| engine.ane_tile_emission_spec(inputs.token_count));
        self.flash_next()
            .read_lanes_for_block_after_write_back_with_ane_tiles(
                &attention_output,
                &attention_read,
                &decoder_layer_weights.post_attention_normalization_weight,
                &flash_next.lane_connections.feed_forward,
                &architecture,
                ffn_ane_spec,
            )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn read_attention_lanes_for_layer(
        &self,
        lane_state: FlashNextLaneState,
        decoder_layer_weights: &Qwen3_5DecoderLayerWeights,
        flash_next: &FlashNextLayerWeights,
        request_state: &mut Qwen4ExpRequestState,
        architecture: &Qwen4ExpArchitecture,
        boundary_checkpoint_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        ane_spec: Option<
            crate::qwen3_5_core::model::attention::mixer_out_engine::AneTileEmissionSpec,
        >,
    ) -> Result<LaneRead, TextExecutionError> {
        let attention_connection = &flash_next.lane_connections.attention;
        let Some(ngram_layer) = &flash_next.ngram_layer else {
            return lane_state.read_lanes_for_block(
                self,
                &decoder_layer_weights.input_normalization_weight,
                attention_connection,
                architecture,
                ane_spec,
            );
        };
        let lanes_before_ngram = lane_state.into_materialized(self)?;
        let lanes_after_ngram = self.flash_next().add_ngram_contribution(
            &lanes_before_ngram,
            ngram_layer,
            request_state,
            architecture,
            boundary_checkpoint_collector,
        )?;
        self.flash_next().read_lanes_for_block_with_ane_tiles(
            &lanes_after_ngram,
            &decoder_layer_weights.input_normalization_weight,
            attention_connection,
            architecture,
            ane_spec,
        )
    }

    /// The layer's attention over the block input: Gated DeltaNet, or full
    /// attention with the sparse-attention indexer.
    #[allow(clippy::too_many_arguments)]
    fn lane_mixing_attention(
        &self,
        block_input: &MlxArray,
        pre_prepared_ane_tiles: Option<&PrePreparedAneInputTiles>,
        pre_dispatched_ane_attention_in: Option<InFlightAneOverlapJob>,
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
            ) => self.forward_linear_attention_with_ane_overlap(
                block_input,
                inputs.token_count,
                inputs.layer_index,
                linear_attention_weights,
                convolution,
                recurrent,
                inputs.boundary_checkpoint_collector.as_deref_mut(),
                pre_prepared_ane_tiles,
                pre_dispatched_ane_attention_in,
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
                self.flash_next().forward_sparse_full_attention_with_warmup(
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
                        pre_prepared_ane_tiles,
                        pre_dispatched_ane_attention_in,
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

/// Pure boundary predicate for inter-layer deferred write-back preservation
/// (#3708): defers on interior Flash-Next boundaries except immediately before
/// the n-gram layer, which adds into materialized lanes before attention norm.
#[must_use]
pub(super) fn should_defer_flash_next_write_back_for_boundary(
    layer_index: usize,
    decoder_layer_count: usize,
    ngram_layer_index: Option<usize>,
    next_layer_has_ngram: bool,
) -> bool {
    let Some(configured_ngram_layer) = ngram_layer_index else {
        return false;
    };
    let next_layer_index = layer_index + 1;
    next_layer_index < decoder_layer_count
        && !next_layer_has_ngram
        && next_layer_index != configured_ngram_layer
}

#[cfg(test)]
#[path = "lane_mixing_decoder_layer_tests.rs"]
mod tests;
