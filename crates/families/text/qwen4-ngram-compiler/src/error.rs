//! Error definitions for Qwen4 N-gram target-row planning, MLX execution, and `EngramEdit` compilation.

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

    #[error("MLX GPU runtime is not enabled in this build")]
    DirectMlxDisabled,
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
