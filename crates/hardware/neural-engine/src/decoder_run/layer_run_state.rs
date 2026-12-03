//! What one layer continues from between two program runs, held on the CPU as
//! the fp16 the programs take: a Gated DeltaNet layer's convolution window
//! and recurrent state, or a full-attention layer's context slots.

use crate::documents::decoder_layer::attention_context_slots::AttentionContextSlots;
use crate::documents::decoder_layer::layer_shape::{AttentionMixerShape, DeltaNetMixerShape};

/// A Gated DeltaNet layer's state after the tokens read so far.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaNetCarry {
    /// `[convolution channels][kernel width − 1]`: the last inputs of the convolution.
    pub convolution_window: Vec<u16>,
    /// `[value channels][key dimension]`.
    pub recurrent_state: Vec<u16>,
}

impl DeltaNetCarry {
    /// The state before any token: all zeros, which are zero bits in fp16.
    #[must_use]
    pub fn empty(mixer_shape: DeltaNetMixerShape) -> Self {
        let heads = mixer_shape.heads;
        Self {
            convolution_window: vec![
                0;
                mixer_shape.convolution_channels()
                    * mixer_shape.convolution_window_width()
            ],
            recurrent_state: vec![0; heads.value_channels() * heads.key_dimension],
        }
    }
}

/// One layer's state, by the kind of its mixer.
#[derive(Clone, Debug)]
pub enum LayerRunState {
    DeltaNet(DeltaNetCarry),
    Attention(AttentionContextSlots),
}

impl LayerRunState {
    #[must_use]
    pub fn empty_deltanet(mixer_shape: DeltaNetMixerShape) -> Self {
        Self::DeltaNet(DeltaNetCarry::empty(mixer_shape))
    }

    /// Empty slots, as many as `mixer_shape.context_token_count`.
    #[must_use]
    pub fn empty_attention(mixer_shape: AttentionMixerShape) -> Self {
        Self::Attention(AttentionContextSlots::empty(
            mixer_shape.key_value_channels(),
            mixer_shape.context_token_count,
        ))
    }

    /// The mixer's name, for an error message.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::DeltaNet(_) => "Gated DeltaNet",
            Self::Attention(_) => "full-attention",
        }
    }
}

#[cfg(test)]
#[path = "layer_run_state_tests.rs"]
mod tests;
