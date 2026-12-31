//! Errors produced by family-agnostic dense SSD layer and embedding streaming.

/// Failures during dense slab planning, shard I/O, or disk embedding row reads.
#[derive(Debug, thiserror::Error)]
pub enum DenseStreamingError {
    #[error("missing decoder layer weights for layer {layer_index}")]
    MissingDecoderLayerWeights { layer_index: usize },
    #[error("invalid dense streaming input: {description}")]
    InvalidInput { description: &'static str },
    #[error("invalid tensor {tensor_name}: {description}")]
    InvalidTensor {
        tensor_name: String,
        description: &'static str,
    },
    #[error("embedding row read failed: {description}")]
    EmbeddingRowRead { description: String },
    #[error("{description}: {source}")]
    WeightSourceDescriptor {
        description: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[cfg(feature = "direct-mlx")]
    #[error(transparent)]
    Runtime(#[from] runtime_integration::MlxRuntimeError),
}

#[cfg(feature = "direct-mlx")]
impl From<mlx_bridge::MlxCError> for DenseStreamingError {
    fn from(captured_error: mlx_bridge::MlxCError) -> Self {
        runtime_integration::MlxRuntimeError::from(captured_error).into()
    }
}
