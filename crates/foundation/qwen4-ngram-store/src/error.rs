//! Domain error types for Qwen4 N-gram artifact inspection, SQL parsing, catalog persistence,
//! and writable checkpoint clone operations.

use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Qwen4NgramStoreError {
    #[error("missing Qwen4 model directory at {model_directory}")]
    MissingModelDirectory { model_directory: PathBuf },

    #[error("I/O failure on {file_path}: {source}")]
    FileIo {
        file_path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid JSON in {file_path}: {source}")]
    InvalidJson {
        file_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("unsupported or malformed Qwen4 configuration field `{field_name}`: {reason}")]
    InvalidConfiguration { field_name: String, reason: String },

    #[error("malformed SafeTensors shard `{file_path}`: {reason}")]
    InvalidSafetensors { file_path: PathBuf, reason: String },

    #[error("missing required Qwen4 tensor `{tensor_name}`")]
    MissingTensor { tensor_name: String },

    #[error("invalid Qwen4 tensor `{tensor_name}`: {reason}")]
    InvalidTensor { tensor_name: String, reason: String },

    #[error(
        "N-gram global row {global_row_id} is outside padded table capacity {padded_row_count}"
    )]
    RowOutOfBounds {
        global_row_id: u64,
        padded_row_count: u64,
    },

    #[error("tokenizer error: {reason}")]
    Tokenizer { reason: String },

    #[error("SQL syntax error: {reason}")]
    SqlSyntax { reason: String },

    #[error("validation error: {reason}")]
    Validation { reason: String },

    #[error("no matching fact found for `{criteria}`")]
    NotFound { criteria: String },
}
