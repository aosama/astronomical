//! Two-tier `NativeDraftVocabulary` shortlist installation and scoring for
//! `Qwen35DenseModel` (native output head, zero rotation overhead).

use crate::forward::Qwen35DenseModel;

text_generation::impl_native_hybrid_shortlist!(
    target_struct = DenseShortlistTarget,
    model = Qwen35DenseModel,
    unseated_expert_bytes = |_this| 0
);
