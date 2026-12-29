//! Module declarations and re-exports for the Qwen4 N-gram staged compilation coordinator.

mod catalog_ops;
mod compile_summary;
pub mod database;
mod joint_component_compile;
mod locality_battery;
pub mod staged_compile;
mod staged_polish;

pub use compile_summary::GroupCompileSummary;
pub use database::Qwen4NgramCompilerSession;
