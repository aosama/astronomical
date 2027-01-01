//! Embedding, chunked prefill, boundary checkpointing, and logits projection
//! for `Qwen35MoeModel`, generated from `text_generation::impl_hybrid_forward_model!`.

use super::model::Qwen35MoeModel;

text_generation::impl_hybrid_forward_model!(Qwen35MoeModel, Qwen35MoePrefillChunkOutcome);
