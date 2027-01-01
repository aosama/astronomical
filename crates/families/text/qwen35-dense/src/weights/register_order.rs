//! Converts eligible 4-bit group-64 or 2-bit group-128 dense projections
//! into M5 register order for row-exact draft-tree verification.

use model_primitives::row_batched_matmul::{RowBatchedMatmulKernels, RowBatchedProjectionError};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::native_fusion;

use super::layer_weights::DenseDecoderLayerWeights;
use super::projection::DenseProjection;

const DENSE_REGISTER_OP: &str = "project dense Qwen3.5 rows through register-ordered matmul";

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
    native_fusion::convert_native_projection_to_register_order(
        runtime,
        kernels,
        projection,
        DENSE_REGISTER_OP,
    )
}

pub fn projection_error(error: RowBatchedProjectionError) -> TextExecutionError {
    native_fusion::native_projection_error(DENSE_REGISTER_OP, error)
}
