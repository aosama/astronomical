//! Error definitions for Qwen4 N-gram target-row planning, MLX execution, and `EngramEdit` compilation.

#[cfg(feature = "direct-mlx")]
use std::sync::atomic::{AtomicBool, Ordering};

use qwen4_ngram_store::error::Qwen4NgramStoreError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Qwen4NgramCompilerError {
    #[error(transparent)]
    Store(#[from] Qwen4NgramStoreError),

    #[error("MLX operation `{operation}` failed: {description}")]
    Mlx {
        operation: &'static str,
        description: String,
    },

    #[error("missing checkpoint tensor `{tensor_name}` while binding Qwen4 weights")]
    MissingWeight { tensor_name: String },

    #[error("invalid Qwen4 N-gram compiler input: {reason}")]
    InvalidInput { reason: String },

    #[error("N-gram operation cancelled by caller")]
    Cancelled,

    #[error("MLX GPU runtime is not enabled in this build")]
    DirectMlxDisabled,
}

/// Returns [`Qwen4NgramCompilerError::Cancelled`] once a cooperative cancellation flag flips true.
#[cfg(feature = "direct-mlx")]
pub(crate) fn check_cancellation_flag(
    cancellation: Option<&AtomicBool>,
) -> Result<(), Qwen4NgramCompilerError> {
    if cancellation.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(Qwen4NgramCompilerError::Cancelled);
    }
    Ok(())
}

#[cfg(feature = "direct-mlx")]
impl From<mlx_bridge::MlxCError> for Qwen4NgramCompilerError {
    fn from(mlx_error: mlx_bridge::MlxCError) -> Self {
        Self::Mlx {
            operation: mlx_error.operation,
            description: mlx_error.description,
        }
    }
}
