//! Shared helpers for converting eligible affine-quantized projections into
//! M5 register order and restoring/dequantizing individual rows for dynamic
//! draft-shortlist scoring.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::register_order_restoration::RestoredMlxRows;
use super::register_ordered_matmul::RegisterOrderedWeight;
use super::register_ordered_plan::RegisterOrderedFormat;
use super::row_batched_quantized_matmul::{RowBatchedMatmulKernels, RowBatchedProjectionError};

/// Attempts to convert an affine-quantized projection into register order and
/// eagerly evaluates its packed code/scale-bias buffers. Returns `Ok(None)`
/// when the packing is unsupported or refused by the device.
pub fn try_convert_quantized_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    packed_weight: &MlxArray,
    quantization_scales: &MlxArray,
    quantization_biases: &MlxArray,
    format: RegisterOrderedFormat,
) -> Result<Option<RegisterOrderedWeight>, RowBatchedProjectionError> {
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
        | Err(RowBatchedProjectionError::UnsupportedQuantization { .. }) => return Ok(None),
        Err(error) => return Err(error),
    };
    runtime
        .evaluate_arrays(&[&converted.codes, &converted.scale_bias_words])
        .map_err(|error| RowBatchedProjectionError::Runtime(error.into()))?;
    Ok(Some(converted))
}

/// Attempts to convert an [`OwnedAffineWeights`] matrix into register order,
/// returning `Ok(None)` when unquantized, unsupported, or refused by the device.
pub fn try_convert_owned_affine_to_register_order(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    weights: &crate::affine_concatenation::OwnedAffineWeights,
) -> Result<Option<RegisterOrderedWeight>, RowBatchedProjectionError> {
    let crate::affine_concatenation::OwnedAffineWeights::Quantized {
        packed_weight,
        quantization_scales,
        quantization_biases,
        quantization_group_size,
        quantization_bits,
    } = weights
    else {
        return Ok(None);
    };
    let Some(format) =
        RegisterOrderedFormat::from_quantization(*quantization_bits, *quantization_group_size)
    else {
        return Ok(None);
    };
    try_convert_quantized_to_register_order(
        runtime,
        kernels,
        packed_weight,
        quantization_scales,
        quantization_biases,
        format,
    )
}

/// Restores and dequantizes the requested `row_ids` from a register-ordered
/// weight back into dense `[row_ids.len(), input]` values.
pub fn dequantize_register_ordered_rows(
    runtime: &MlxRuntime,
    converted: &RegisterOrderedWeight,
    row_ids: &[i32],
    restoration_operation: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    let restored: RestoredMlxRows = converted.restored_rows(runtime, row_ids).map_err(|error| {
        MlxRuntimeError::RuntimeOperation {
            operation: restoration_operation,
            description: error.to_string(),
        }
    })?;
    Ok(runtime.dequantize_affine(
        &restored.packed_weight,
        &restored.scales,
        &restored.biases,
        converted.format.group_size(),
        converted.format.bits(),
    )?)
}
