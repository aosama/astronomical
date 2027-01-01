//! `DFlashDraftTarget` implementation lending Prism's rotated embeddings and
//! output-head logits to a hosted DFlash2 drafter.

use super::model::PrismTernaryModel;

text_generation::impl_dflash_draft_target!(
    PrismTernaryModel,
    runtime: runtime,
    embed_array: embed_token_array,
    embed_host_ids: embed_tokens,
    head_logits: |self, hidden_rows| self.project(hidden_rows, &self.weights.output_head),
);
