//! Model-agnostic backend contract for SQL schema introspection and diagnostic
//! query-plan execution (`#3451`).
//!
//! Implementing this trait per sparse MoE family (`Qwen 4` today, `Ergo` next)
//! keeps the DDL renderer, `EXPLAIN ANALYZE` formatter, and CLI decoupled from
//! architecture-specific tensor layouts and Metal execution paths.

use std::path::Path;

use thiserror::Error;

use crate::schema::DatabaseSchema;

#[cfg(feature = "direct-mlx")]
use crate::explain::{ExplainAnalyzeOptions, ExplainAnalyzeReport};

/// Errors returned while inspecting a checkpoint schema or running an opt-in
/// diagnostic `EXPLAIN ANALYZE` pass.
#[derive(Debug, Error)]
pub enum ModelSqlError {
    #[error("model directory does not exist: {path}")]
    MissingModelDirectory { path: String },
    #[error("model validation failed: {detail}")]
    ArtifactValidation { detail: String },
    #[error("checkpoint is not a supported sparse MoE architecture: {detail}")]
    UnsupportedArchitecture { detail: String },
    #[error("invalid query request: {detail}")]
    InvalidQuery { detail: String },
    #[error("UniqueViolation: {detail}")]
    UniqueViolation { detail: String },
    #[error("diagnostic execution failed: {detail}")]
    Execution { detail: String },
}

/// Shared contract implemented by each supported sparse MoE model family.
pub trait ModelDatabaseBackend {
    /// Human-readable family name (for example `"qwen4"`).
    fn family_name(&self) -> &'static str;

    /// Inspects checkpoint configuration and SafeTensors headers on disk
    /// without touching the GPU, emitting the four-tier [`DatabaseSchema`].
    fn describe_schema(&self, model_directory: &Path) -> Result<DatabaseSchema, ModelSqlError>;

    /// Executes an opt-in diagnostic pass for `options` on the GPU and returns
    /// the Postgres-style [`ExplainAnalyzeReport`].
    #[cfg(feature = "direct-mlx")]
    fn explain_analyze(
        &self,
        model_directory: &Path,
        options: &ExplainAnalyzeOptions,
    ) -> Result<ExplainAnalyzeReport, ModelSqlError>;
}
