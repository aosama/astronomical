//! `DFlashDraftTarget` implementation lending Prism's rotated embeddings and
//! output-head logits to a hosted DFlash2 drafter.

use super::model::PrismTernaryModel;

text_generation::impl_hybrid_dflash_target!(PrismTernaryModel);
