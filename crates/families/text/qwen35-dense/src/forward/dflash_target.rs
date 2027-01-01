//! `DFlashDraftTarget` implementation lending dense Qwen 3.5 embeddings and
//! output-head logits to a hosted DFlash2 drafter.

use super::model::Qwen35DenseModel;

text_generation::impl_hybrid_dflash_target!(Qwen35DenseModel);
