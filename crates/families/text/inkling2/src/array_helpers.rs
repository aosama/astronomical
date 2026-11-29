//! Small array steps several parts of the forward share.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

pub(crate) fn float32(runtime: &MlxRuntime, rows: &MlxArray) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.astype(rows, MlxDtype::Float32)?)
}

pub(crate) fn float32_scalar(
    runtime: &MlxRuntime,
    scalar: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.array_from_f32(&[scalar], &[])?)
}

/// RMS normalization with no learned weight, computed in float32 as the
/// reference does: block sources and message gates compare unit-RMS rows.
pub(crate) fn unweighted_rms(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    epsilon: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.rms_norm_without_weight(&float32(runtime, rows)?, epsilon)?)
}

/// Takes one entry along `axis` and drops that axis.
pub(crate) fn select_along_axis(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    axis: usize,
    entry_index: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = rows.shape();
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    starts[axis] = entry_index;
    stops[axis] = entry_index + 1;
    let entry = runtime.slice(rows, &starts, &stops, &vec![1; shape.len()])?;
    let mut entry_shape = shape;
    entry_shape.remove(axis);
    Ok(runtime.reshape(&entry, &entry_shape)?)
}

/// Every `stride`-th entry of the last axis, starting at `first_entry`.
pub(crate) fn stride_last_axis(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    first_entry: i32,
    stride: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = rows.shape();
    let last_axis = shape.len() - 1;
    let mut starts = vec![0; shape.len()];
    let mut strides = vec![1; shape.len()];
    starts[last_axis] = first_entry;
    strides[last_axis] = stride;
    Ok(runtime.slice(rows, &starts, &shape, &strides)?)
}

/// `cap * tanh(rows / cap)`: the identity near zero, bounded by `cap`.
pub(crate) fn softcap(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    cap: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let cap = float32_scalar(runtime, cap)?;
    Ok(runtime.multiply(&runtime.tanh(&runtime.divide(rows, &cap)?)?, &cap)?)
}

pub(crate) fn forward_error(description: &str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "run the Inkling 2 forward",
        description: description.to_owned(),
    }
}
