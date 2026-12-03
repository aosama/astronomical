//! Any one of Ternary-Bonsai-2-2B's 24 decoder layers as the programs the
//! whole model runs (issue #2900, rung 4): a prompt program reading a block
//! of tokens and a reply program reading one, both from the state the layer
//! carries. Every fourth layer is full attention; its programs read the
//! earlier tokens from a fixed number of context slots.

use std::error::Error;

use neural_engine::decoder_run::layer_program_run::RotaryPositions;
use neural_engine::decoder_run::layer_run_state::LayerRunState;
use neural_engine::documents::decoder_layer::attention_layer::attention_layer_graph;
use neural_engine::documents::decoder_layer::deltanet_layer::{
    LayerStageOutputs, deltanet_layer_graph,
};
use neural_engine::documents::mil_graph::MilGraph;

use super::bonsai_attention_layer::{BonsaiAttentionLayer, ROTARY_BASE, bonsai_attention_shape};
use super::bonsai_layer_weights::{BonsaiDeltaNetLayer, DELTANET_MIXER_SHAPE, bonsai_layer_shape};
use super::ternary_checkpoint::TernaryCheckpoint;

pub(crate) const LAYER_COUNT: usize = 24;
/// Layers 3, 7, … 23 are full attention (`full_attention_interval`).
const FULL_ATTENTION_INTERVAL: usize = 4;
/// Tokens one prompt program reads: eight recurrence chunks.
pub(crate) const PROMPT_BLOCK_TOKEN_COUNT: usize = 512;
/// Key and value slots a full-attention layer keeps, which bounds the
/// context: 2,048 tokens in all, the ones being read included, since their
/// keys and values take slots too.
pub(crate) const CONTEXT_SLOT_COUNT: usize = 2048;
pub(crate) const ROTARY_POSITIONS: RotaryPositions = RotaryPositions { base: ROTARY_BASE };

/// One layer's weights, by the kind of its mixer.
pub(crate) enum BonsaiLayer {
    DeltaNet(Box<BonsaiDeltaNetLayer>),
    Attention(Box<BonsaiAttentionLayer>),
}

/// Whether layer `layer_index` is one of the full-attention layers.
pub(crate) fn is_attention_layer(layer_index: usize) -> bool {
    (layer_index + 1).is_multiple_of(FULL_ATTENTION_INTERVAL)
}

/// Layer `layer_index`'s state before any token.
pub(crate) fn empty_layer_state(layer_index: usize) -> LayerRunState {
    if is_attention_layer(layer_index) {
        LayerRunState::empty_attention(bonsai_attention_shape(CONTEXT_SLOT_COUNT))
    } else {
        LayerRunState::empty_deltanet(DELTANET_MIXER_SHAPE)
    }
}

impl BonsaiLayer {
    pub(crate) fn read(checkpoint: &mut TernaryCheckpoint, layer_index: usize) -> Self {
        if is_attention_layer(layer_index) {
            Self::Attention(Box::new(BonsaiAttentionLayer::read(
                checkpoint,
                layer_index,
            )))
        } else {
            Self::DeltaNet(Box::new(BonsaiDeltaNetLayer::read(checkpoint, layer_index)))
        }
    }

    pub(crate) fn kind_name(&self) -> &'static str {
        match self {
            Self::DeltaNet(_) => "DeltaNet",
            Self::Attention(_) => "attention",
        }
    }

    /// Weights a lookup table could not hold exactly.
    pub(crate) fn merged_weight_count(&self) -> usize {
        match self {
            Self::DeltaNet(layer) => layer.merged_weight_count,
            Self::Attention(layer) => layer.merged_weight_count,
        }
    }

    /// The program reading `token_count` tokens from the layer's state.
    pub(crate) fn graph(&self, token_count: usize) -> Result<MilGraph, Box<dyn Error>> {
        let layer_shape = bonsai_layer_shape(token_count);
        Ok(match self {
            Self::DeltaNet(layer) => deltanet_layer_graph(
                layer_shape,
                DELTANET_MIXER_SHAPE,
                &layer.weights(),
                LayerStageOutputs::LayerOnly,
            )?,
            Self::Attention(layer) => attention_layer_graph(
                layer_shape,
                bonsai_attention_shape(CONTEXT_SLOT_COUNT),
                &layer.weights(),
            )?,
        })
    }
}
