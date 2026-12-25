//! Typed error surface shared by all `model-sql` backends, patch stores, and
//! CLI/REST callers (`#3451`).

use thiserror::Error;

/// Errors returned while inspecting a checkpoint schema, reading/writing a
/// `.patch.json` sidecar, or executing diagnostic `EXPLAIN` / DML queries.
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
