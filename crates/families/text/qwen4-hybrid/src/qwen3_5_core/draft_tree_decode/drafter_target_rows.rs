//! The shared model as a DFlash drafter's target: the drafter borrows its
//! embedding rows and output head, so it has no vocabulary of its own and
//! its logits are the target's. The text model is this base.

use crate::qwen3_5_core::model::Qwen3_5ModelBase;

text_generation::impl_dflash_draft_target!(
    Qwen3_5ModelBase,
    runtime: runtime,
    embed_array: context_free_token_meanings,
    embed_host_ids: context_free_token_meanings_for_host_ids,
    head_logits: |self, hidden_rows| {
        self.quantized_linear(hidden_rows, &self.weights.language_model_head_weights)
    },
);
