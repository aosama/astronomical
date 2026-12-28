//! Module declarations and re-exports for the Qwen4 N-gram staged compilation coordinator.

mod catalog_ops;
pub mod database;
mod locality_battery;
pub mod staged_compile;
mod staged_polish;

pub use database::Qwen4NgramCompilerSession;
pub use staged_compile::GroupCompileSummary;
