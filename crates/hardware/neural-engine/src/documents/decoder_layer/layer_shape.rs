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

/// The full-attention mixer's own sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionMixerShape {
    pub query_head_count: usize,
    /// Fewer than the query heads: each key-value head serves a group of them.
    pub key_value_head_count: usize,
    pub head_dimension: usize,
    /// How many leading dimensions of a head the rotary embedding turns.
    pub rotary_dimension: usize,
    /// Slots of earlier tokens' keys and values the program reads from its
    /// inputs: its context size. Zero for a program that starts a prompt.
    pub context_token_count: usize,
}

impl AttentionMixerShape {
    #[must_use]
    pub fn query_channels(&self) -> usize {
        self.query_head_count * self.head_dimension
    }

    #[must_use]
    pub fn key_value_channels(&self) -> usize {
        self.key_value_head_count * self.head_dimension
    }

    /// Rows of the stacked projection: each query head's queries and gate,
    /// then the keys, then the values.
    #[must_use]
    pub fn projected_channels(&self) -> usize {
        2 * self.query_channels() + 2 * self.key_value_channels()
    }

    /// Pairs of dimensions the rotary embedding turns in each head.
    #[must_use]
    pub fn rotary_pair_count(&self) -> usize {
        self.rotary_dimension / 2
    }

    /// Query heads reading one key-value head.
    #[must_use]
    pub fn queries_per_key_value_head(&self) -> usize {
        self.query_head_count / self.key_value_head_count.max(1)
    }
}
