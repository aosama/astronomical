//! What a table does to the arrays of any family's page: make a zeroed
//! array with a slot per expert, write one expert's row into a slot, and
//! detach a table from the graphs its writes left behind.
//!
//! `slice_update` donates the destination buffer when the row is uniquely held,
//! so only that expert row is copied instead of the whole packed page. A
//! family's `ExpertSlotPage` applies the two array steps to each of its
//! arrays.

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use engine_core::expert_paging::ExpertSlotPage;
use mlx_bridge::MlxArray;

/// Convenience trait for cloning expert weights without importing the runtime.
pub(super) trait RetainedReferenceOk {
    fn retained_reference_ok(&self) -> Self;
}

impl<Page: ExpertSlotPage> RetainedReferenceOk for Page {
    fn retained_reference_ok(&self) -> Self {
        self.retained_page().unwrap()
    }
}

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

/// Evaluates then detaches every array of one warm-table owner.
///
/// Row-writes leave the table arrays with lazy graphs whose inputs pin each
/// source buffer — the streamed page of a fill, the retired tensor of a
/// growth — for the table's lifetime. Evaluating first materializes the
/// writes; detaching then strips the provenance so those sources free. The
/// buffer stays valid for later reads and writes.
pub fn materialize_and_detach_table_weights<Page: ExpertSlotPage>(
    runtime: &MlxRuntime,
    weights: &Page,
) -> Result<(), MlxRuntimeError> {
    let mut array_references = Vec::new();
    weights.append_page_arrays(&mut array_references);
    runtime.evaluate_arrays(&array_references)?;
    for array in array_references {
        mlx_c_fork::detach_array(array).map_err(|error| MlxRuntimeError::RuntimeOperation {
            operation: "detach a warm table from its lazy graph",
            description: error.to_string(),
        })?;
    }
    Ok(())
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
    if destination_shape.len() < 2 {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "write expert row into slot",
            description: "expert weight arrays must have at least two dimensions".to_owned(),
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
