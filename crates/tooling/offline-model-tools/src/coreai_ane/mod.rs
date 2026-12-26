//! `cargo xtask coreai-ane (compile | package | inspect)` — ahead-of-time
//! Apple `CoreAI` (`macOS 27+`) Neural Engine specialization, asset packaging,
//! and asset inspection wrapper over `xcrun coreai-build` (issue #3544).

pub mod arguments;
pub mod runner;

pub use runner::run;
