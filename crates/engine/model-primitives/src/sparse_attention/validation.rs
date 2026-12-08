//! Shared geometry, dtype validation, and single-output Metal launch helpers
//! for sparse attention primitive launchers.

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

pub(super) const SIMD_WIDTH: i32 = 32;

pub(super) fn validate_supported_activation_dtype(
    dtype: MlxDtype,
    operation: &'static str,
    description: &'static str,
) -> Result<(), MlxRuntimeError> {
    if !matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    ) {
        return Err(sparse_attention_geometry_error(operation, description));
    }
    Ok(())
}

pub(super) struct SingleOutputKernelLaunch<'a> {
    pub(super) kernel: &'a MlxMetalKernel,
    pub(super) inputs: &'a [&'a MlxArray],
    pub(super) output_shape: Vec<i32>,
    pub(super) output_dtype: MlxDtype,
    pub(super) grid: [i32; 3],
    pub(super) threadgroup: [i32; 3],
    pub(super) template: &'a [MlxMetalKernelTemplateArgument],
    pub(super) operation: &'static str,
}

pub(super) fn invoke_single_output_metal_kernel(
    runtime: &MlxRuntime,
    launch: SingleOutputKernelLaunch<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let outputs = [MlxMetalKernelOutput::new(
        launch.output_shape,
        launch.output_dtype,
    )];
    let mut kernel_outputs = runtime.apply_metal_kernel(
        launch.kernel,
        launch.inputs,
        &outputs,
        launch.grid,
        launch.threadgroup,
        launch.template,
    )?;
    kernel_outputs.pop().ok_or_else(|| {
        sparse_attention_geometry_error(
            launch.operation,
            "sparse attention kernel returned no output",
        )
    })
}

pub(super) fn sparse_attention_geometry_error(
    operation: &'static str,
    description: &'static str,
) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation,
        description: description.to_owned(),
    }
}
