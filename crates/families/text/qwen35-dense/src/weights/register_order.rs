//! Converts eligible 4-bit group-64 or 2-bit group-128 dense projections
//! into M5 register order for row-exact draft-tree verification.

use model_primitives::row_batched_matmul::{RowBatchedMatmulKernels, RowBatchedProjectionError};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use super::layer_weights::DenseDecoderLayerWeights;
use super::projection::{DenseProjection, DenseProjectionStorage};

/// Converts every eligible projection in `layer` into register order.
pub fn convert_layer_projections_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    layer: &mut DenseDecoderLayerWeights,
) -> Result<usize, TextExecutionError> {
    text_generation::layers::hybrid_weights::convert_hybrid_layer_projections(
        runtime,
        kernels,
        layer,
        convert_dense_projection_to_register_order,
    )
}

/// Converts a single bound dense projection into register order when eligible.
pub fn convert_dense_projection_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut DenseProjection,
) -> Result<usize, TextExecutionError> {
    text_generation::layers::hybrid_weights::convert_single_hybrid_projection(
        runtime,
        kernels,
        projection,
        |proj| proj.bound().map(|weights| (weights, ())),
        |proj, converted, ()| proj.storage = DenseProjectionStorage::RegisterOrdered(converted),
        projection_error,
    )
}

pub fn projection_error(error: RowBatchedProjectionError) -> TextExecutionError {
    TextExecutionError::from(MlxRuntimeError::RuntimeOperation {
        operation: "project dense Qwen3.5 rows through register-ordered matmul",
        description: error.to_string(),
    })
}
