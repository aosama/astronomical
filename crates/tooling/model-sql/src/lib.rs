//! Multi-family SQL-like database CLI and model-family drivers for
//! `DESCRIBE SCHEMA`, `EXPLAIN ANALYZE`, and Dual-Engine transactional DML
//! (`#3451`).
//!
//! Pure-Rust contracts (`schema`, `explain`, `patch`, `dml`, `backend`) live
//! in `crates/contracts/model-sql-contract` (Layer 0) and are re-exported here;
//! this tooling crate holds only the backend registry, family drivers
//! (`qwen4/`), and CLI frontend so production serving never compiles CLI code.

pub mod backend_registry;
pub mod cli;
pub mod cli_dml;
pub mod qwen4;

#[cfg(test)]
mod backend_registry_tests;
#[cfg(test)]
mod cli_tests;

pub use backend_registry::resolve_backend_for_model;
pub use model_sql_contract::{
    ModelDatabaseBackend, ModelSqlError, backend, binary_units, dml, error, explain, patch, schema,
    verification,
};
pub use qwen4::Qwen4DatabaseBackend;
