//! Checked source-payload byte arithmetic for streamed expert pages.

/// Calculates the packed source bytes for a page from one expert's payload.
#[must_use]
pub fn source_expert_page_payload_bytes(
    source_bytes_per_expert: u64,
    selected_expert_count: usize,
) -> Option<u64> {
    source_bytes_per_expert.checked_mul(u64::try_from(selected_expert_count).ok()?)
}
