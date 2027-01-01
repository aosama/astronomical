//! Thin adapter delegating retained expert-page payload sizing to
//! `astro-expert-cache`.

use crate::qwen3_5_text::expert_streaming::expert_pager::ExpertPagingError;
use engine_core::expert_paging::QuantizedExpertLayerPlan;

pub fn retained_expert_layer_page_payload_bytes(
    layer_plan: &QuantizedExpertLayerPlan,
    selected_expert_count: usize,
) -> Result<u64, ExpertPagingError> {
    ::astro_expert_cache::pager::retained_expert_layer_page_payload_bytes(
        layer_plan,
        selected_expert_count,
        || ExpertPagingError::InvalidPagingPlan {
            description: "retained expert-page payload byte count overflowed".to_owned(),
        },
    )
}
