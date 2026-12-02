//! The small parts every vision tower component is built from.
//!
//! The tower is published in bfloat16 and runs in it; only the activation
//! is computed wide, as the reference's `_precise_gelu` does. Each step
//! here is the reference's own MLX operation, in its order, so the tower's
//! rows round exactly as the reference's do.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::network::{TensorScope, WeightArrays, narrowed, wide_scalar, widened};

/// A dense projection, `rows · weightᵀ (+ bias)`, as `nn.Linear` computes
/// it: one fused `addmm` when it has a bias.
pub(crate) struct DenseProjection {
    /// Stored `[outputs, inputs]`, transposed once at load.
    transposed_weight: MlxArray,
    bias: Option<MlxArray>,
}

impl DenseProjection {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        has_bias: bool,
        input_width: i32,
        output_width: i32,
    ) -> Result<Self, MlxRuntimeError> {
        let weight = tensors.required("weight")?;
        require_shape(
            &weight,
            &[output_width, input_width],
            "a projection's weight",
        )?;
        let bias = if has_bias {
            let bias = tensors.required("bias")?;
            require_shape(&bias, &[output_width], "a projection's bias")?;
            Some(bias)
        } else {
            None
        };
        Ok(Self {
            transposed_weight: tensors.runtime().transpose_axes(&weight, &[1, 0])?,
            bias,
        })
    }

    pub(crate) fn apply(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        match &self.bias {
            Some(bias) => Ok(runtime.addmm(bias, rows, &self.transposed_weight, 1.0, 1.0)?),
            None => Ok(runtime.matmul(rows, &self.transposed_weight)?),
        }
    }
}

impl WeightArrays for DenseProjection {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.transposed_weight);
        if let Some(bias) = &self.bias {
            arrays.push(bias);
        }
    }
}

/// A layer norm with its learned scale and shift.
pub(crate) struct LayerNorm {
    weight: MlxArray,
    bias: MlxArray,
    epsilon: f32,
}

impl LayerNorm {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        width: i32,
        epsilon: f32,
    ) -> Result<Self, MlxRuntimeError> {
        let weight = tensors.required("weight")?;
        let bias = tensors.required("bias")?;
        require_shape(&weight, &[width], "a layer norm's weight")?;
        require_shape(&bias, &[width], "a layer norm's bias")?;
        Ok(Self {
            weight,
            bias,
            epsilon,
        })
    }

    pub(crate) fn apply(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        Ok(runtime.layer_norm(rows, &self.weight, &self.bias, self.epsilon)?)
    }
}

impl WeightArrays for LayerNorm {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.weight);
        arrays.push(&self.bias);
    }
}

/// Exact GELU computed in float32 and narrowed back, written as MLX's
/// `nn.gelu` writes it: `x · (1 + erf(x / √2)) / 2`. Dividing by √2 rather
/// than multiplying by its inverse is part of matching the reference.
pub(crate) fn wide_gelu(
    runtime: &MlxRuntime,
    rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let compact_dtype = rows.dtype();
    let wide_rows = widened(runtime, rows)?;
    let square_root_of_two = wide_scalar(runtime, std::f32::consts::SQRT_2)?;
    let error_function = runtime.erf(&runtime.divide(&wide_rows, &square_root_of_two)?)?;
    let one = wide_scalar(runtime, 1.0)?;
    let two = wide_scalar(runtime, 2.0)?;
    let scaled = runtime.multiply(&wide_rows, &runtime.add(&one, &error_function)?)?;
    narrowed(runtime, &runtime.divide(&scaled, &two)?, compact_dtype)
}

/// A tensor must have the shape the pack description gives it, or the pack
/// is not one this tower reads.
pub(crate) fn require_shape(
    tensor: &MlxArray,
    expected_shape: &[i32],
    what: &str,
) -> Result<(), MlxRuntimeError> {
    if tensor.shape() == expected_shape {
        return Ok(());
    }
    Err(tower_error(&format!(
        "{what} is shaped {:?}, not {expected_shape:?}",
        tensor.shape()
    )))
}

pub(crate) fn tower_error(description: &str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "run the Inkling 2 vision tower",
        description: description.to_owned(),
    }
}
