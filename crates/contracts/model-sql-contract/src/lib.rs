//! Pure-Rust contracts for Astronomical's SQL-over-LLM interface (`#3451`).
//!
//! Sits in `crates/contracts/` (Layer 0) with zero MLX, hardware, foundation,
//! or model-family dependencies so `apps/daemon`, `crates/serving/`,
//! `crates/families/`, and `crates/tooling/model-sql` can share the exact same
//! `DatabaseSchema`, `ExplainAnalyzeReport`, `ModelPatchStore` (`.patch.json`),
//! Way 1 cosine-gated vector math, and `ModelDatabaseBackend` trait.

pub mod backend;
pub mod binary_units;
pub mod dml;
pub mod error;
pub mod explain;
pub mod patch;
pub mod schema;
pub mod verification;

pub use backend::ModelDatabaseBackend;
pub use error::ModelSqlError;
