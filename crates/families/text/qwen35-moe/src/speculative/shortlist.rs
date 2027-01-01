//! Two-tier `NativeDraftVocabulary` shortlist installation and scoring for
//! [`Qwen35MoeModel`], accounting for unseated expert payload bytes so
//! SSD-streamed MoE sessions select the compact (~78 MiB) static shortlist.

use crate::forward::Qwen35MoeModel;

text_generation::impl_native_hybrid_shortlist!(
    target_struct = MoeShortlistTarget,
    model = Qwen35MoeModel,
    unseated_expert_bytes = |this| {
        this.memory_budget
            .complete_expert_payload_bytes
            .saturating_sub(this.held_expert_payload_bytes())
    }
);
