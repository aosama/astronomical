//! Draft-tree verification and commit over `Qwen35DenseModel`.

use crate::forward::Qwen35DenseModel;

text_generation::impl_hybrid_draft_tree_and_round!(
    Qwen35DenseModel,
    DenseDraftTreeVerification,
    DenseTreeLayerRows,
    "dense tree decoder state kind does not match layer weights"
);
