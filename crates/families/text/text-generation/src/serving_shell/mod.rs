//! Production `TextExecutionCore`-backed serving shell shared by isolated
//! 1-lane hybrid text families (`qwen35-dense`, `prism-ternary`, and
//! `qwen35-moe`).

#[cfg(feature = "direct-mlx")]
pub mod backend;
pub mod draft_cost_ledger;
#[cfg(feature = "direct-mlx")]
pub mod engine;
#[cfg(feature = "direct-mlx")]
pub mod loaded_model;
#[cfg(feature = "direct-mlx")]
mod model_loading;
#[cfg(feature = "direct-mlx")]
mod prompt_reading;
#[cfg(feature = "direct-mlx")]
mod reply_writing;
#[cfg(feature = "direct-mlx")]
mod request_start;
#[cfg(all(test, feature = "direct-mlx"))]
mod serving_shell_tests;
#[cfg(feature = "direct-mlx")]
mod speculative_decode;
pub mod startup_macros;
pub mod unavailable;

#[cfg(feature = "direct-mlx")]
pub use backend::{HybridEngineSettings, HybridServingBackend};
#[cfg(feature = "direct-mlx")]
pub use engine::{
    HybridEngineRequest, HybridExecutionCore, HybridReplyDrafting, HybridRequestExtension,
    HybridTextInferenceExecution,
};
#[cfg(feature = "direct-mlx")]
pub use loaded_model::HybridLoadedModel;
#[cfg(feature = "direct-mlx")]
pub use startup_macros::start_hybrid_serving_engine;
pub use unavailable::{UnavailableInferenceExecution, start_unavailable_serving_engine};
