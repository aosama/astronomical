//! SQL-like database schema introspection (`DESCRIBE SCHEMA`) and opt-in GPU
//! query-plan execution (`EXPLAIN ANALYZE` / Logit Lens `SELECT`) over sparse
//! MoE models (`#3451`).
//!
//! Kept under `crates/tooling/` so production serving (`astronomicald`,
//! `astronomical-inference-worker`, and `qwen35`'s hot Metal decode loop)
//! incurs zero compilation or runtime overhead.

pub mod backend;
pub mod binary_units;
pub mod cli;
pub mod cli_dml;
pub mod explain;
pub mod patch;
pub mod qwen4;
pub mod schema;

#[cfg(test)]
mod cli_tests;

pub use backend::{ModelDatabaseBackend, ModelSqlError};
pub use qwen4::Qwen4DatabaseBackend;
