//! Converts 2-bit group-128 (or 4-bit group-64) Prism projections into M5
//! register order, preserving their shared `HadamardRotation`.

use std::rc::Rc;

use model_primitives::row_batched_matmul::{RowBatchedMatmulKernels, RowBatchedProjectionError};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use super::layer_weights::PrismDecoderLayerWeights;
use super::projection::{
    HadamardRotatedRegisterOrderedWeights, PrismAffineWeights, PrismProjection,
    PrismProjectionStorage,
};
use crate::rotation::HadamardRotation;

/// Converts every eligible projection in `layer` into register order.
pub fn convert_layer_projections_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    layer: &mut PrismDecoderLayerWeights,
) -> Result<usize, TextExecutionError> {
    text_generation::layers::hybrid_weights::convert_hybrid_layer_projections(
        runtime,
        kernels,
        layer,
        convert_prism_projection_to_register_order,
    )
}

/// Converts a single Prism projection into register order when its packing matches
/// `RegisterOrderedFormat`. Returns `1` if converted, `0` otherwise.
pub fn convert_prism_projection_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut PrismProjection,
) -> Result<usize, TextExecutionError> {
    text_generation::layers::hybrid_weights::convert_single_hybrid_projection(
        runtime,
        kernels,
        projection,
        |proj| extract_convertible(&proj.storage),
        |proj, converted, rotation| {
            proj.storage = match rotation {
                Some(rotation) => PrismProjectionStorage::HadamardRotatedRegisterOrdered(
                    HadamardRotatedRegisterOrderedWeights {
                        weight: converted,
                        rotation,
                    },
                ),
                None => PrismProjectionStorage::RegisterOrdered(converted),
            };
        },
        projection_error,
    )
}

fn extract_convertible(
    storage: &PrismProjectionStorage,
) -> Option<(&PrismAffineWeights, Option<Rc<HadamardRotation>>)> {
    match storage {
        PrismProjectionStorage::Bound(w) => Some((w, None)),
        PrismProjectionStorage::HadamardRotated(r) => {
            Some((&r.weights, Some(Rc::clone(&r.rotation))))
        }
        _ => None,
    }
}

pub fn projection_error(error: RowBatchedProjectionError) -> TextExecutionError {
    TextExecutionError::from(MlxRuntimeError::RuntimeOperation {
        operation: "project Prism rows through the register-ordered matmul",
        description: error.to_string(),
    })
}
