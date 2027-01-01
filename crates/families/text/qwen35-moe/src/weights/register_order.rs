//! Converts eligible `qwen35-moe` untied output-head projections into M5
//! register order for draft-tree verification.

use model_primitives::row_batched_matmul::{RowBatchedMatmulKernels, RowBatchedProjectionError};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::native_fusion;

use super::projection::MoeProjection;

const MOE_REGISTER_OP: &str = "project qwen35-moe rows through register-ordered matmul";

/// Converts one bound projection into M5 register order when eligible.
pub fn convert_moe_projection_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut MoeProjection,
) -> Result<usize, TextExecutionError> {
    native_fusion::convert_native_projection_to_register_order(
        runtime,
        kernels,
        projection,
        MOE_REGISTER_OP,
    )
}

pub fn projection_error(error: RowBatchedProjectionError) -> TextExecutionError {
    native_fusion::native_projection_error(MOE_REGISTER_OP, error)
}
