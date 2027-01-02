//! Shared foundation utilities for Astronomical workspace tooling crates
//! (`xtask-ci`, `xtask-checks`, `xtask-app`, `xtask-bench`, and the `xtask`
//! facade).
//!
//! Keeping process execution, Cargo metadata parsing, atomic filesystem writes,
//! timestamp formatting, 5-second progress/ETA reporting, and CLI dispatch
//! helpers in one lightweight leaf crate breaks circular dependencies and
//! eliminates cross-module duplication across tooling domains.

pub mod cli;
pub mod filesystem_helpers;
pub mod process;
pub mod repository_root;
pub mod step_log;
pub mod time;
pub mod workspace_metadata;
pub mod workspace_source_walk;
