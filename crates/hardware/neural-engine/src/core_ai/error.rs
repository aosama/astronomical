//! Errors returned by the weak-linked macOS 27+ Apple `CoreAI.framework` bridge.

use thiserror::Error;

pub(super) const CORE_AI_ERROR_CAPACITY: usize = 512;
pub(super) const DEFAULT_BOOKMARK_BUFFER_CAPACITY: usize = 64 * 1024;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CoreAiError {
    #[error("path or identifier contained an interior NUL byte")]
    InteriorNul,
    #[error("Apple CoreAI failed to load model: {0}")]
    Load(String),
    #[error("Apple CoreAI failed to specialize model: {0}")]
    Specialize(String),
    #[error("Apple CoreAI bookmark operation failed: {0}")]
    Bookmark(String),
    #[error("Apple CoreAI function error: {0}")]
    Function(String),
    #[error("invalid CoreAI tensor shape for `{name}`: expected {expected} elements, got {actual}")]
    TensorElementCount {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("failed to decode CoreAI metadata JSON: {0}")]
    MetadataDecode(String),
}
