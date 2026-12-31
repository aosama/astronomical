//! Thin re-export of `text_generation::speculative::draft_model_status_report`.

pub use text_generation::speculative::draft_model_status_report::{
    KERNELS_UNAVAILABLE_REASON, draft_load_skip_reason, draft_runtime_and_status,
    failed_load_status, load_outcome_status,
};
