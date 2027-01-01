//! Embedding, chunked prefill, boundary checkpointing, and logits projection
//! for `Qwen35DenseModel`, generated from `text_generation::impl_hybrid_forward_model!`.

use super::model::Qwen35DenseModel;

text_generation::impl_hybrid_forward_model!(Qwen35DenseModel, DensePrefillChunkOutcome);
