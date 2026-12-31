//! Family-agnostic sparse-expert paging primitives: read planning,
//! execution mode policy, per-request/direct-fetch tallies, and layer-page
//! geometry helpers.

mod direct_expert_fetch_tally;
mod paged_execution_mode;
mod record_read_plan;
mod request_expert_storage_read_tally;
#[cfg(feature = "direct-mlx")]
mod retained_page_payload;

pub use direct_expert_fetch_tally::{
    DirectExpertFetchCounts, DirectExpertFetchOutcome, DirectExpertFetchTally,
};
pub use paged_execution_mode::PagedExecutionMode;
pub use record_read_plan::{StorageSlice, plan_record_reads};
pub use request_expert_storage_read_tally::RequestExpertStorageReadTally;
#[cfg(feature = "direct-mlx")]
pub use retained_page_payload::{
    count_layers_in_state, retained_expert_layer_geometries,
    retained_expert_layer_page_payload_bytes,
};
