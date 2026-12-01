//! What a table does to one array of any family's page, whose first axis
//! is the expert: make a zeroed array with a slot per expert, and write one
//! expert's row into a slot.
//!
//! `slice_update` donates the destination buffer when the row is uniquely
//! held, so only that expert row is copied instead of the whole array.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Replaces the leading (expert-axis) dimension of one projection array with
/// `slot_count_i32` zero-filled rows, keeping every other axis and the dtype.
pub fn pad_array_to_warm_capacity(
    runtime: &MlxRuntime,
    streamed_array: &MlxArray,
    slot_count_i32: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut warm_shape = streamed_array.shape();
    let Some(expert_axis) = warm_shape.first_mut() else {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "create warm table weights",
            description: "expert weight arrays must have at least one dimension".to_owned(),
        });
    };
    *expert_axis = slot_count_i32;
    Ok(runtime.zeros(&warm_shape, streamed_array.dtype())?)
}

/// Slices one expert row from `source` (axis 0, index `source_row`) and writes
/// it into `slot` of `destination` (axis 0). Uses `slice_update` which donates
/// the destination buffer when row-contiguous and uniquely held, so the write
/// copies only the one expert row instead of the whole tensor.
pub fn write_row_into_slot(
    runtime: &MlxRuntime,
    destination: &MlxArray,
    source: &MlxArray,
    source_row: i32,
    slot: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let destination_shape = destination.shape();
    // One dimension is an array with a single value an expert, such as a
    // scale per expert; the row is then that one value.
    if destination_shape.is_empty() {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "write expert row into slot",
            description: "expert weight arrays must have an expert dimension".to_owned(),
        });
    }
    // Slice the source expert row: [source_row, 0.., 0..] .. [source_row+1, end, end]
    let mut source_starts = vec![0_i32; destination_shape.len()];
    let mut source_stops = destination_shape.clone();
    let source_strides = vec![1_i32; destination_shape.len()];
    source_starts[0] = source_row;
    source_stops[0] = source_row + 1;
    let expert_row = runtime.slice(source, &source_starts, &source_stops, &source_strides)?;
    // Write that row into `slot` of the destination.
    let mut slot_starts = vec![0_i32; destination_shape.len()];
    let mut slot_stops = destination_shape.clone();
    let slot_strides = vec![1_i32; destination_shape.len()];
    slot_starts[0] = slot;
    slot_stops[0] = slot + 1;
    let updated = runtime.slice_update(
        destination,
        &expert_row,
        &slot_starts,
        &slot_stops,
        &slot_strides,
    )?;
    Ok(updated)
}
