//! Converts 2-bit group-128 (or 4-bit group-64) Prism projections into M5
//! register order, preserving their shared `HadamardRotation`.

use std::rc::Rc;

use model_primitives::row_batched_matmul::{
    RegisterOrderedFormat, RegisterOrderedWeight, RowBatchedMatmulKernels,
    RowBatchedProjectionError,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use super::layer_weights::{PrismDecoderLayerWeights, layer_projections};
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
    let mut converted_count = 0;
    for projection in layer_projections(layer) {
        converted_count += convert_projection_to_register_order(runtime, kernels, projection)?;
    }
    Ok(converted_count)
}

/// Converts a single projection into register order when its packing matches
/// `RegisterOrderedFormat`. Returns `1` if converted, `0` otherwise.
pub fn convert_projection_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    projection: &mut PrismProjection,
) -> Result<usize, TextExecutionError> {
    let Some((affine, format, rotation)) = extract_convertible(&projection.storage) else {
        return Ok(0);
    };
    let PrismAffineWeights::Quantized {
        packed_weight,
        quantization_scales,
        quantization_biases,
        ..
    } = affine
    else {
        return Ok(0);
    };
    let converted = match RegisterOrderedWeight::convert_with_format(
        runtime,
        kernels,
        packed_weight,
        quantization_scales,
        quantization_biases,
        format,
    ) {
        Ok(converted) => converted,
        Err(RowBatchedProjectionError::Refused(_))
        | Err(RowBatchedProjectionError::UnsupportedQuantization { .. }) => return Ok(0),
        Err(error) => return Err(projection_error(error)),
    };
    runtime.evaluate_arrays(&[&converted.codes, &converted.scale_bias_words])?;
    projection.storage = match rotation {
        Some(rotation) => PrismProjectionStorage::HadamardRotatedRegisterOrdered(
            HadamardRotatedRegisterOrderedWeights {
                weight: converted,
                rotation,
            },
        ),
        None => PrismProjectionStorage::RegisterOrdered(converted),
    };
    Ok(1)
}

fn extract_convertible(
    storage: &PrismProjectionStorage,
) -> Option<(
    &PrismAffineWeights,
    RegisterOrderedFormat,
    Option<Rc<HadamardRotation>>,
)> {
    let (affine, rotation) = match storage {
        PrismProjectionStorage::Bound(w) => (w, None),
        PrismProjectionStorage::HadamardRotated(r) => (&r.weights, Some(Rc::clone(&r.rotation))),
        _ => return None,
    };
    let PrismAffineWeights::Quantized {
        quantization_bits,
        quantization_group_size,
        ..
    } = affine
    else {
        return None;
    };
    let format =
        RegisterOrderedFormat::from_quantization(*quantization_bits, *quantization_group_size)?;
    Some((affine, format, rotation))
}

pub fn projection_error(error: RowBatchedProjectionError) -> TextExecutionError {
    TextExecutionError::from(MlxRuntimeError::RuntimeOperation {
        operation: "project Prism rows through the register-ordered matmul",
        description: error.to_string(),
    })
}
