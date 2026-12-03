//! The earlier tokens' keys and values a full-attention program reads: a
//! fixed number of slots a layer, held on the CPU between program runs as the
//! fp16 the programs take.
//!
//! After each run the caller appends the keys and values the program returned
//! for its own tokens. Nothing is computed here: it is the copy between two
//! programs, and the mask telling the next program which slots hold a token.

use super::causal_attention::MASKED_SCORE;
use super::layer_error::DecoderLayerError;
use crate::weights::half_precision::f32_to_f16_bits;

/// `[key-value channels][slots]` keys and values and the `[slots]` mask.
#[derive(Clone, Debug)]
pub struct AttentionContextSlots {
    key_value_channels: usize,
    slot_count: usize,
    held_token_count: usize,
    keys: Vec<u16>,
    values: Vec<u16>,
    mask: Vec<u16>,
}

impl AttentionContextSlots {
    /// Slots holding no token: every one masked.
    #[must_use]
    pub fn empty(key_value_channels: usize, slot_count: usize) -> Self {
        Self {
            key_value_channels,
            slot_count,
            held_token_count: 0,
            keys: vec![0; key_value_channels * slot_count],
            values: vec![0; key_value_channels * slot_count],
            mask: vec![f32_to_f16_bits(MASKED_SCORE); slot_count],
        }
    }

    /// Writes a program's `[key-value channels][tokens]` keys and values into
    /// the next free slots and unmasks them.
    pub fn append(
        &mut self,
        new_keys: &[u16],
        new_values: &[u16],
    ) -> Result<(), DecoderLayerError> {
        let channels = self.key_value_channels;
        if channels == 0
            || new_keys.len() != new_values.len()
            || !new_keys.len().is_multiple_of(channels)
        {
            return Err(DecoderLayerError::ContextTokensNotWhole {
                key_count: new_keys.len(),
                value_count: new_values.len(),
                key_value_channels: channels,
            });
        }
        let new_token_count = new_keys.len() / channels;
        if self.held_token_count + new_token_count > self.slot_count {
            return Err(DecoderLayerError::ContextSlotsFull {
                slot_count: self.slot_count,
                held_token_count: self.held_token_count,
                new_token_count,
            });
        }
        if new_token_count == 0 {
            return Ok(());
        }
        let first_slot = self.held_token_count;
        for channel_index in 0..channels {
            let slot_start = channel_index * self.slot_count + first_slot;
            let token_start = channel_index * new_token_count;
            self.keys[slot_start..slot_start + new_token_count]
                .copy_from_slice(&new_keys[token_start..token_start + new_token_count]);
            self.values[slot_start..slot_start + new_token_count]
                .copy_from_slice(&new_values[token_start..token_start + new_token_count]);
        }
        self.mask[first_slot..first_slot + new_token_count].fill(f32_to_f16_bits(0.0));
        self.held_token_count += new_token_count;
        Ok(())
    }

    /// Tokens held so far, which is also the next token's position.
    #[must_use]
    pub fn held_token_count(&self) -> usize {
        self.held_token_count
    }

    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    #[must_use]
    pub fn keys(&self) -> &[u16] {
        &self.keys
    }

    #[must_use]
    pub fn values(&self) -> &[u16] {
        &self.values
    }

    #[must_use]
    pub fn mask(&self) -> &[u16] {
        &self.mask
    }
}

#[cfg(test)]
#[path = "attention_context_slots_tests.rs"]
mod tests;
