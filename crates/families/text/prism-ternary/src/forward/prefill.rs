//! Embedding, chunked prefill, boundary checkpointing, and logits projection
//! for `PrismTernaryModel`, generated from `text_generation::impl_hybrid_forward_model!`.

use super::model::PrismTernaryModel;

text_generation::impl_hybrid_forward_model!(PrismTernaryModel, PrismPrefillChunkOutcome);
