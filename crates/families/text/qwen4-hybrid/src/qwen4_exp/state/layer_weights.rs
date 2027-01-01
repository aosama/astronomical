//! The weights Flash-Next adds to a Qwen 3.5 decoder layer: the two
//! hyper-connections that replace its norms, the sparse-attention indexer of
//! a full-attention layer, and the n-gram layer's projections.
//!
//! The n-gram table itself is not here: it stays on the SSD and is read row
//! by row (`ngram_table`), so only its small projections are bound.

use std::any::Any;
use std::collections::HashMap;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::configuration::{Qwen3_5Config, Qwen4ExpArchitecture};
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5DecoderLayerWeights;
use crate::qwen3_5_core::model_math::dense_projection::{
    Qwen3_5DenseProjection, Qwen3_5ProjectionStorage,
};
use crate::qwen3_5_core::model_math::flash_next_attachments::{
    FlashNextLaneMixerAttachment, FlashNextLayerAttachment, FlashNextWeightBinder,
};
use crate::qwen3_5_core::model_math::fused_projections::{
    FusedDownAndWriteBack, concatenate_bound_projections,
};
use crate::qwen3_5_core::model_math::weights::{
    Qwen3_5Weights, take_dense_projection, take_tensor,
};

use super::super::hyper_connection::HyperConnectionWeights;

/// Everything Flash-Next adds to one decoder layer.
#[derive(Debug)]
pub struct FlashNextLayerWeights {
    pub lane_connections: LayerLaneConnections,
    /// On full-attention layers.
    pub sparse_attention_indexer: Option<SparseAttentionIndexerWeights>,
    /// On the one n-gram layer.
    pub ngram_layer: Option<NgramLayerWeights>,
}

impl FlashNextLayerWeights {
    pub fn take(
        bound_tensors: &mut HashMap<String, MlxArray>,
        config: &Qwen3_5Config,
        architecture: &Qwen4ExpArchitecture,
        layer_index: usize,
    ) -> Result<Self, TextExecutionError> {
        let layer_prefix = format!("language_model.model.layers.{layer_index}");
        let sparse_attention_indexer = if config.decoder_layer_is_full_attention(layer_index) {
            Some(SparseAttentionIndexerWeights::take(
                bound_tensors,
                config,
                &layer_prefix,
            )?)
        } else {
            None
        };
        let ngram_layer = if architecture.ngram_layer_index as usize == layer_index {
            Some(NgramLayerWeights::take(
                bound_tensors,
                config,
                &layer_prefix,
            )?)
        } else {
            None
        };
        Ok(Self {
            lane_connections: LayerLaneConnections::take(bound_tensors, config, &layer_prefix)?,
            sparse_attention_indexer,
            ngram_layer,
        })
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.lane_connections.append_array_references(arrays);
        if let Some(indexer) = &self.sparse_attention_indexer {
            indexer.append_array_references(arrays);
        }
        if let Some(ngram_layer) = &self.ngram_layer {
            ngram_layer.append_array_references(arrays);
        }
    }
}

/// The hyper-connections around a layer's attention and expert blocks.
#[derive(Debug)]
pub struct LayerLaneConnections {
    pub attention: HyperConnectionWeights,
    pub feed_forward: HyperConnectionWeights,
}

impl LayerLaneConnections {
    pub fn take(
        bound_tensors: &mut HashMap<String, MlxArray>,
        config: &Qwen3_5Config,
        layer_prefix: &str,
    ) -> Result<Self, TextExecutionError> {
        Ok(Self {
            attention: HyperConnectionWeights::take(
                bound_tensors,
                config,
                &format!("{layer_prefix}.attn_hyper_connection"),
                true,
            )?,
            feed_forward: HyperConnectionWeights::take(
                bound_tensors,
                config,
                &format!("{layer_prefix}.mlp_hyper_connection"),
                true,
            )?,
        })
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.attention.append_array_references(arrays);
        self.feed_forward.append_array_references(arrays);
    }
}

/// A full-attention layer's sparse-attention indexer.
#[derive(Debug)]
pub struct SparseAttentionIndexerWeights {
    /// Projects the query heads and the one key head together.
    pub query_key_projection: Qwen3_5DenseProjection,
    /// `1 + deviation`, float32.
    pub query_norm_scale: MlxArray,
    pub key_norm_scale: MlxArray,
}

impl SparseAttentionIndexerWeights {
    pub fn take(
        bound_tensors: &mut HashMap<String, MlxArray>,
        config: &Qwen3_5Config,
        layer_prefix: &str,
    ) -> Result<Self, TextExecutionError> {
        let indexer_prefix = format!("{layer_prefix}.self_attn.indexer");
        Ok(Self {
            query_key_projection: take_dense_projection(
                bound_tensors,
                config,
                &format!("{indexer_prefix}.index_qk_proj"),
            )?,
            query_norm_scale: take_tensor(
                bound_tensors,
                format!("{indexer_prefix}.q_layernorm.weight"),
            )?,
            key_norm_scale: take_tensor(
                bound_tensors,
                format!("{indexer_prefix}.k_layernorm.weight"),
            )?,
        })
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.query_key_projection.append_array_references(arrays);
        arrays.push(&self.query_norm_scale);
        arrays.push(&self.key_norm_scale);
    }
}

/// The n-gram layer's projections, norms, convolution and hash constants.
#[derive(Debug)]
pub struct NgramLayerWeights {
    pub key_projection: Qwen3_5DenseProjection,
    pub value_projection: Qwen3_5DenseProjection,
    /// `1 + deviation`, float32, one per lane feature.
    pub key_norm_scale: MlxArray,
    pub query_norm_scale: MlxArray,
    pub convolution_norm_scale: MlxArray,
    /// Depthwise kernel, `[lane features, kernel, 1]`.
    pub convolution_weight: MlxArray,
    pub hash_multipliers: MlxArray,
    pub head_vocabulary_sizes: MlxArray,
    pub head_row_offsets: MlxArray,
    /// Optional scalar multiplier applied to gathered n-gram rows (shipped by Qwen4-MoE).
    pub embedding_weight_scale: Option<MlxArray>,
}

impl NgramLayerWeights {
    pub fn take(
        bound_tensors: &mut HashMap<String, MlxArray>,
        config: &Qwen3_5Config,
        layer_prefix: &str,
    ) -> Result<Self, TextExecutionError> {
        let ngram_prefix = format!("{layer_prefix}.ple");
        Ok(Self {
            key_projection: take_dense_projection(
                bound_tensors,
                config,
                &ngram_tensor_name(&ngram_prefix, "key_proj"),
            )?,
            value_projection: take_dense_projection(
                bound_tensors,
                config,
                &ngram_tensor_name(&ngram_prefix, "value_proj"),
            )?,
            key_norm_scale: take_tensor(
                bound_tensors,
                ngram_tensor_name(&ngram_prefix, "norm_key.weight"),
            )?,
            query_norm_scale: take_tensor(
                bound_tensors,
                ngram_tensor_name(&ngram_prefix, "norm_query.weight"),
            )?,
            convolution_norm_scale: take_tensor(
                bound_tensors,
                ngram_tensor_name(&ngram_prefix, "norm_conv.weight"),
            )?,
            convolution_weight: take_tensor(
                bound_tensors,
                ngram_tensor_name(&ngram_prefix, "conv1d.weight"),
            )?,
            hash_multipliers: take_tensor(
                bound_tensors,
                ngram_tensor_name(&ngram_prefix, "ple_embedding.layer_multipliers"),
            )?,
            head_vocabulary_sizes: take_tensor(
                bound_tensors,
                ngram_tensor_name(&ngram_prefix, "ple_embedding.ngram_heads_vocab_sizes"),
            )?,
            head_row_offsets: take_tensor(
                bound_tensors,
                ngram_tensor_name(&ngram_prefix, "ple_embedding.ngram_heads_offsets"),
            )?,
            embedding_weight_scale: bound_tensors.remove(&ngram_tensor_name(
                &ngram_prefix,
                "ple_embedding.ngram_embedding.weight_scale",
            )),
        })
    }

    pub fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.key_projection.append_array_references(arrays);
        self.value_projection.append_array_references(arrays);
        arrays.extend([
            &self.key_norm_scale,
            &self.query_norm_scale,
            &self.convolution_norm_scale,
            &self.convolution_weight,
            &self.hash_multipliers,
            &self.head_vocabulary_sizes,
            &self.head_row_offsets,
        ]);
        if let Some(embedding_weight_scale) = &self.embedding_weight_scale {
            arrays.push(embedding_weight_scale);
        }
    }
}

fn ngram_tensor_name(ngram_prefix: &str, name: &str) -> String {
    format!("{ngram_prefix}.{name}")
}

/// Fuses `[mix_down; write_back]` on one hyper-connection when both share
/// compatible quantization and input width.
pub fn fuse_hyper_connection_projections(
    runtime: &MlxRuntime,
    connection: &mut HyperConnectionWeights,
) -> Result<Option<u64>, MlxRuntimeError> {
    let Some(write_back) = connection.write_back.as_ref() else {
        return Ok(None);
    };
    let fused_name = format!("{}+block_inject_weight", connection.mix_down.module_name);
    let Some((combined, widths, added_padding_bytes)) =
        concatenate_bound_projections(runtime, &fused_name, &[&connection.mix_down, write_back])?
    else {
        return Ok(None);
    };
    connection.mix_down.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    if let Some(write_back_mut) = connection.write_back.as_mut() {
        write_back_mut.storage = Qwen3_5ProjectionStorage::FusedIntoParent;
    }
    connection.fused_down_and_write_back = Some(FusedDownAndWriteBack {
        combined,
        mix_down_width: widths[0],
        write_back_width: widths[1],
    });
    Ok(Some(added_padding_bytes))
}

impl FlashNextLayerAttachment for FlashNextLayerWeights {
    fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        FlashNextLayerWeights::append_array_references(self, arrays);
    }

    fn fuse_hyper_connections(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<(usize, u64), MlxRuntimeError> {
        let mut fused_count = 0;
        let mut added_padding_bytes = 0_u64;
        if let Some(added_bytes) =
            fuse_hyper_connection_projections(runtime, &mut self.lane_connections.attention)?
        {
            fused_count += 1;
            added_padding_bytes = added_padding_bytes.saturating_add(added_bytes);
        }
        if let Some(added_bytes) =
            fuse_hyper_connection_projections(runtime, &mut self.lane_connections.feed_forward)?
        {
            fused_count += 1;
            added_padding_bytes = added_padding_bytes.saturating_add(added_bytes);
        }
        Ok((fused_count, added_padding_bytes))
    }

    fn sparse_indexer_query_key_projection_mut(&mut self) -> Option<&mut Qwen3_5DenseProjection> {
        self.sparse_attention_indexer
            .as_mut()
            .map(|indexer| &mut indexer.query_key_projection)
    }
}

impl FlashNextLaneMixerAttachment for HyperConnectionWeights {
    fn append_array_references<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        HyperConnectionWeights::append_array_references(self, arrays);
    }

    fn fuse_hyper_connection(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<Option<u64>, MlxRuntimeError> {
        fuse_hyper_connection_projections(runtime, self)
    }

    fn project_final_vocabulary_logits(
        &self,
        model: &crate::qwen3_5_core::model::Qwen3_5ModelBase,
        hidden_states: &MlxArray,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef(model).lane_mixed_vocabulary_logits(
            hidden_states,
            self,
            token_count,
        )
    }
}

/// Concrete [`FlashNextWeightBinder`] that binds Flash-Next / Qwen 4 layer
/// weights and final lane mixers into [`Qwen3_5Weights`].
pub struct Qwen4ExpWeightBinder;

impl FlashNextWeightBinder for Qwen4ExpWeightBinder {
    fn take_layer_weights(
        &self,
        bound_tensors: &mut HashMap<String, MlxArray>,
        layer_context: crate::qwen3_5_core::model_math::flash_next_attachments::FlashNextLayerBindContext<'_>,
    ) -> Result<Box<dyn FlashNextLayerAttachment>, TextExecutionError> {
        Ok(Box::new(FlashNextLayerWeights::take(
            bound_tensors,
            layer_context.qwen3_5_config,
            layer_context.architecture,
            layer_context.decoder_layer_index,
        )?))
    }

    fn take_final_lane_mixer(
        &self,
        bound_tensors: &mut HashMap<String, MlxArray>,
        qwen3_5_config: &Qwen3_5Config,
    ) -> Result<Box<dyn FlashNextLaneMixerAttachment>, TextExecutionError> {
        Ok(Box::new(HyperConnectionWeights::take(
            bound_tensors,
            qwen3_5_config,
            "language_model.model.hyper_connection_mixer",
            false,
        )?))
    }
}

/// Downcasts one decoder layer's Flash-Next attachment, when present.
#[must_use]
pub fn flash_next_layer_weights(
    layer: &Qwen3_5DecoderLayerWeights,
) -> Option<&FlashNextLayerWeights> {
    layer.flash_next_as::<FlashNextLayerWeights>()
}

/// Downcasts one decoder layer's Flash-Next attachment mutably, when present.
#[must_use]
pub fn flash_next_layer_weights_mut(
    layer: &mut Qwen3_5DecoderLayerWeights,
) -> Option<&mut FlashNextLayerWeights> {
    layer
        .flash_next
        .as_deref_mut()
        .and_then(|attachment| (attachment as &mut dyn Any).downcast_mut::<FlashNextLayerWeights>())
}

/// Downcasts the model's final lane mixer attachment, when present.
#[must_use]
pub fn final_lane_mixer_weights(weights: &Qwen3_5Weights) -> Option<&HyperConnectionWeights> {
    weights
        .final_lane_mixer
        .as_deref()
        .and_then(|attachment| (attachment as &dyn Any).downcast_ref::<HyperConnectionWeights>())
}
