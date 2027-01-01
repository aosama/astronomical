//! Draft-tree verification and commit over `PrismTernaryModel`.

use crate::forward::PrismTernaryModel;

text_generation::impl_hybrid_draft_tree_and_round!(
    PrismTernaryModel,
    PrismDraftTreeVerification,
    PrismTreeLayerRows,
    "Prism tree decoder state kind does not match layer weights"
);
