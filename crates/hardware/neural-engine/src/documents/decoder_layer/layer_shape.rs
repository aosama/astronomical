//! The sizes one decoder layer program is written for.

use crate::documents::gated_delta_layout::GatedDeltaHeads;

/// What every decoder layer of the model shares, and the tokens one program
/// reads at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecoderLayerShape {
    pub hidden_channels: usize,
    pub intermediate_channels: usize,
    /// The width of one Prism Hadamard block.
    pub rotation_block_size: usize,
    pub rms_norm_epsilon: f32,
    /// Tokens per program run: a prompt's chunk, or one reply token.
    pub token_count: usize,
}

/// The Gated DeltaNet mixer's own sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaNetMixerShape {
    pub heads: GatedDeltaHeads,
    /// Taps of the causal depthwise convolution before the recurrence.
    pub convolution_kernel_width: usize,
    /// Tokens per recurrence chunk when a program reads more than one token.
    pub recurrence_chunk_token_count: usize,
}

impl DeltaNetMixerShape {
    /// Queries, keys and values side by side, the convolution's channels.
    #[must_use]
    pub fn convolution_channels(&self) -> usize {
        2 * self.heads.key_channels() + self.heads.value_channels()
    }

    /// Earlier tokens the convolution reads before a program's first token.
    #[must_use]
    pub fn convolution_window_width(&self) -> usize {
        self.convolution_kernel_width.saturating_sub(1)
    }
}
