//! Re-export of `LayerProbeShape` from `astro-expert-cache` plus Qwen3.5's
//! attention-kind probe layer selector.

pub use ::astro_expert_cache::governance::LayerProbeShape;

use crate::qwen3_5_text::model::Qwen3_5Model;

impl Qwen3_5Model {
    /// The first linear-attention layer and the first full-attention layer.
    pub(in crate::qwen3_5_text::model) fn probe_layer_indexes(&self) -> Vec<usize> {
        let layer_count = self.config.layer_count() as usize;
        let mut probe_layer_indexes = Vec::with_capacity(2);
        for wants_full_attention in [false, true] {
            for layer_index in 0..layer_count {
                if self.config.decoder_layer_is_full_attention(layer_index) == wants_full_attention
                {
                    probe_layer_indexes.push(layer_index);
                    break;
                }
            }
        }
        probe_layer_indexes
    }
}
