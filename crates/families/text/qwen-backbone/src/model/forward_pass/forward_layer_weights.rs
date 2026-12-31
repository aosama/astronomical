//! Where one forward finds each decoder layer's weights (issue #1985).
//!
//! A sparse model binds every decoder layer at load. A dense model
//! gets each layer from its streamer: a kept layer,
//! or one read from the SSD for this forward alone.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::AstroDecoderStateCacheState;
use crate::model::Qwen3_5Model;
use crate::model::dense_layer_streamer::DenseLayerWeights;
use crate::model::layer_submission::{LayerGroupSubmission, LayerSubmission};
use crate::qwen3_5_core::model::tree_layer_attention::TreeLayerRows;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderLayerWeights;
use text_generation::execution_error::TextExecutionError;

/// Where a forward finds one decoder layer.
pub enum ForwardLayerWeights<'model> {
    Bound(&'model Qwen3_5DecoderLayerWeights),
    Dense(DenseLayerWeights),
}

impl ForwardLayerWeights<'_> {
    pub fn decoder_layer_weights(&self) -> &Qwen3_5DecoderLayerWeights {
        match self {
            Self::Bound(bound_layer_weights) => bound_layer_weights,
            Self::Dense(dense_layer_weights) => dense_layer_weights.decoder_layer_weights(),
        }
    }

    /// Whether this layer was read for this forward alone, so its bytes
    /// free once it completes.
    pub const fn is_streamed(&self) -> bool {
        matches!(self, Self::Dense(dense_layer_weights) if dense_layer_weights.is_streamed())
    }

    /// Whether this layer's tensors alias a pre-mapped reusable streaming slab.
    pub const fn uses_pre_mapped_slot(&self) -> bool {
        matches!(self, Self::Dense(dense_layer_weights) if dense_layer_weights.uses_pre_mapped_slot())
    }

    /// Records submitted GPU roots reading this layer's reusable streaming slab.
    pub fn record_slot_in_flight_roots(
        &self,
        roots: &[&MlxArray],
    ) -> Result<(), TextExecutionError> {
        match self {
            Self::Bound(_) => Ok(()),
            Self::Dense(dense_layer_weights) => {
                dense_layer_weights
                    .record_slot_in_flight_roots(roots)
                    .map_err(crate::qwen3_5_core::model::disk_embedding_rows::dense_streaming_error_to_text_execution_error)
            }
        }
    }

    /// How this layer reaches the GPU in a forward at `layer_group_submission`.
    pub const fn submission(
        &self,
        layer_group_submission: LayerGroupSubmission,
    ) -> LayerSubmission {
        LayerSubmission::for_layer(
            matches!(self, Self::Dense(_)),
            self.is_streamed(),
            layer_group_submission.forward_token_count,
        )
    }
}

impl crate::qwen3_5_core::model::draft_tree_verification::TreeLayerWeights
    for ForwardLayerWeights<'_>
{
    fn decoder_layer_weights(&self) -> &Qwen3_5DecoderLayerWeights {
        ForwardLayerWeights::decoder_layer_weights(self)
    }

    fn submit_streamed_tree_layer_outputs(
        &self,
        runtime: &MlxRuntime,
        layer_output: &MlxArray,
        layer_rows: &TreeLayerRows,
        layer_model_state: &AstroDecoderStateCacheState,
    ) -> Result<bool, TextExecutionError> {
        if !self.uses_pre_mapped_slot() {
            return Ok(false);
        }
        let mut layer_roots = Vec::with_capacity(9);
        layer_roots.push(layer_output);
        layer_rows.append_evaluation_arrays(&mut layer_roots);
        if let AstroDecoderStateCacheState::AppendOnlyAttention { attention } = layer_model_state {
            if let Some(keys_state) = attention.keys_state() {
                layer_roots.push(keys_state);
            }
            if let Some(values_state) = attention.values_state() {
                layer_roots.push(values_state);
            }
        }
        runtime.async_eval_arrays(&layer_roots)?;
        self.record_slot_in_flight_roots(&layer_roots)?;
        Ok(true)
    }
}

impl Qwen3_5Model {
    /// The weights a forward uses for one decoder layer: the bound weights,
    /// or for a dense model the streamer's kept or freshly read layer.
    pub fn forward_layer_weights(
        &self,
        layer_index: usize,
    ) -> Result<ForwardLayerWeights<'_>, TextExecutionError> {
        self.load_forward_layer_weights(layer_index, false)
    }

    /// Like [`Self::forward_layer_weights`], loading streamed dense layers
    /// into pre-mapped reusable `UInt8` Metal slabs (zero cross-stream waits)
    /// for passes that submit and register every streamed layer's GPU roots.
    pub fn forward_layer_weights_for_streaming_pass(
        &self,
        layer_index: usize,
    ) -> Result<ForwardLayerWeights<'_>, TextExecutionError> {
        self.load_forward_layer_weights(layer_index, true)
    }

    fn load_forward_layer_weights(
        &self,
        layer_index: usize,
        use_streaming_slot: bool,
    ) -> Result<ForwardLayerWeights<'_>, TextExecutionError> {
        let Some(dense_layer_streamer) = &self.dense_layer_streamer else {
            return self
                .weights
                .decoder_layer_weights
                .get(layer_index)
                .map(ForwardLayerWeights::Bound)
                .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index });
        };
        let norm_offsets_apply = self.weights.raw_hugging_face_norm_offsets_apply();
        let dense_layer_weights = if use_streaming_slot {
            dense_layer_streamer.layer_weights_in_streaming_slot(
                &self.runtime,
                &self.config,
                norm_offsets_apply,
                layer_index,
            )?
        } else {
            dense_layer_streamer.layer_weights(
                &self.runtime,
                &self.config,
                norm_offsets_apply,
                layer_index,
            )?
        };
        Ok(ForwardLayerWeights::Dense(dense_layer_weights))
    }
}
