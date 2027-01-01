//! Per-activation memoized group-sum input cache shared across sibling
//! register-ordered projections reading the same normalized tensor.

use std::cell::RefCell;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use super::register_ordered_matmul::{
    ProjectionInput, RegisterOrderedWeight, register_ordered_matmul_any_rows,
    register_ordered_projection,
};
use super::register_ordered_plan::{REGISTER_ORDERED_ROWS_PER_DISPATCH, RegisterOrderedFormat};
use super::row_batched_quantized_matmul::{RowBatchedMatmulKernels, RowBatchedProjectionError};

/// Memoizes one plain `ProjectionInput` (per-group sums) across sibling
/// register-ordered projections reading the same `activations` tensor.
pub struct PlainRegisterOrderedInputCache {
    cached: RefCell<Option<(RegisterOrderedFormat, MlxDtype, ProjectionInput)>>,
}

impl Default for PlainRegisterOrderedInputCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PlainRegisterOrderedInputCache {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cached: RefCell::new(None),
        }
    }

    /// Projects `activations` through `weight`, preparing and memoizing group
    /// sums once when `activations` spans `2..=128` rows.
    pub fn project(
        &self,
        runtime: &MlxRuntime,
        kernels: &RowBatchedMatmulKernels,
        activations: &MlxArray,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, RowBatchedProjectionError> {
        let key = (weight.format, weight.parameter_dtype);
        if let Some((stored_format, stored_dtype, prepared)) = self.cached.borrow().as_ref()
            && (*stored_format, *stored_dtype) == key
        {
            return register_ordered_projection(runtime, kernels, prepared, weight);
        }
        let rows_shape = activations.shape();
        let row_count: i32 = if rows_shape.is_empty() {
            0
        } else {
            rows_shape[..rows_shape.len() - 1].iter().product()
        };
        let matched;
        let input_rows = if activations.dtype() == weight.parameter_dtype {
            activations
        } else {
            matched = runtime.astype(activations, weight.parameter_dtype)?;
            &matched
        };
        if (2..=REGISTER_ORDERED_ROWS_PER_DISPATCH).contains(&row_count) {
            let prepared =
                ProjectionInput::prepare_for_format(runtime, kernels, input_rows, weight.format)?;
            let output = register_ordered_projection(runtime, kernels, &prepared, weight)?;
            *self.cached.borrow_mut() = Some((key.0, key.1, prepared));
            return Ok(output);
        }
        register_ordered_matmul_any_rows(runtime, kernels, input_rows, weight)
    }
}
