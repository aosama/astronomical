//! Rust-owned Qwen expert streaming and resident-promotion source metadata.

mod complete_page_multiplication;
mod expert_page_streaming;
mod paged_expert_weights;
mod pager_state;
mod session_stats;

#[cfg(all(test, feature = "direct-mlx"))]
mod complete_page_multiplication_tests;
#[cfg(all(test, feature = "direct-mlx"))]
mod execution_error_conversion_tests;
#[cfg(test)]
mod expert_page_admission_label_tests;
#[cfg(all(test, feature = "direct-mlx"))]
mod expert_subset_tests;

pub use complete_page_multiplication::codebook_page_multiplies_without_transient_decode;
pub use expert_page_streaming::Qwen3_5ExpertStreamingRequestShape;
pub use paged_expert_weights::Qwen3_5PagedExpertWeights;
pub use pager_state::{ExpertPagingError, Qwen3_5ExpertPager};
