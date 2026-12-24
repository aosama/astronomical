//! The sizes one decoder layer program is written for.

use super::layer_error::DecoderLayerError;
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
    /// Number of projected query/key heads before grouped repeat-interleave
    /// expansion to `heads.head_count` value heads (equal to `heads.head_count`
    /// on 2B; half on 4B/9B where `linear_num_key_heads = 16` and
    /// `linear_num_value_heads = 32`).
    pub key_head_count: usize,
    /// Taps of the causal depthwise convolution before the recurrence.
    pub convolution_kernel_width: usize,
    /// Tokens per recurrence chunk when a program reads more than one token.
    pub recurrence_chunk_token_count: usize,
}

impl DeltaNetMixerShape {
    /// Projected query or key channels before grouped key-head expansion.
    #[must_use]
    pub fn convolution_key_channels(&self) -> usize {
        self.key_head_count * self.heads.key_dimension
    }

    /// How many value heads share each projected query/key head.
    pub fn key_head_repeat_factor(&self) -> Result<usize, DecoderLayerError> {
        if self.key_head_count == 0 || !self.heads.head_count.is_multiple_of(self.key_head_count) {
            return Err(DecoderLayerError::UnevenDeltaNetKeyGroups {
                value_head_count: self.heads.head_count,
                key_head_count: self.key_head_count,
            });
        }
        Ok(self.heads.head_count / self.key_head_count)
    }

    /// Queries, keys and values side by side, the convolution's channels.
    #[must_use]
    pub fn convolution_channels(&self) -> usize {
        2 * self.convolution_key_channels() + self.heads.value_channels()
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
