//! Shared Metal activation-norm dispatch and validation helpers reused across
//! diffusion image VAE decoders (`flux2-klein`, `qwen-image-21`).

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::VaePrimitiveError;

/// Shared pair of pre-declared Metal kernels plus backend availability flag
/// used by diffusion image VAE decoders.
pub struct VaeMetalKernelPair {
    primary: MlxMetalKernel,
    secondary: MlxMetalKernel,
    is_metal_available: bool,
    label: &'static str,
}

impl std::fmt::Debug for VaeMetalKernelPair {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct(self.label)
            .field("is_metal_available", &self.is_metal_available)
            .finish()
    }
}

impl VaeMetalKernelPair {
    /// Wraps two pre-declared Metal kernels and probes Metal availability once.
    #[must_use]
    pub fn from_declared(
        label: &'static str,
        primary: MlxMetalKernel,
        secondary: MlxMetalKernel,
    ) -> Self {
        Self {
            primary,
            secondary,
            is_metal_available: is_metal_backend_available(),
            label,
        }
    }

    #[must_use]
    pub const fn is_metal_available(&self) -> bool {
        self.is_metal_available
    }

    #[must_use]
    pub const fn primary(&self) -> &MlxMetalKernel {
        &self.primary
    }

    #[must_use]
    pub const fn secondary(&self) -> &MlxMetalKernel {
        &self.secondary
    }
}

/// Probes whether MLX Metal execution is available on the current host.
#[must_use]
pub fn is_metal_backend_available() -> bool {
    mlx_bridge::metal_is_available().unwrap_or(false)
}

/// Dispatches a single-output NHWC channel-normalization Metal kernel
/// templated on `(T, C, APPLY_SILU)`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_nhwc_norm_apply_kernel(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    inputs: &[&MlxArray],
    output_shape: [i32; 4],
    dtype: MlxDtype,
    apply_silu: bool,
    grid_dims: [i32; 3],
    threadgroup_dims: [i32; 3],
    kernel_label: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    let templates: [MlxMetalKernelTemplateArgument; 3] = [
        dtype_arg("T", dtype),
        int_arg("C", output_shape[3]),
        int_arg("APPLY_SILU", i32::from(apply_silu)),
    ];
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        inputs,
        &[MlxMetalKernelOutput::new(output_shape.to_vec(), dtype)],
        grid_dims,
        threadgroup_dims,
        &templates,
    )?;
    pop_metal_output(&mut outputs, kernel_label)
}

/// Returns whether `dtype` is supported by Astronomical's fused image VAE
/// Metal kernels (`BFloat16` and `Float32`).
#[must_use]
pub fn is_supported_metal_activation_dtype(dtype: MlxDtype) -> bool {
    matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float32)
}

/// Pops the single declared output tensor from a Metal kernel dispatch, turning
/// an empty result into a descriptive runtime error naming `kernel_label`.
pub fn pop_metal_output(
    outputs: &mut Vec<MlxArray>,
    kernel_label: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: kernel_label,
            description: format!(
                "{kernel_label} Metal kernel returned fewer outputs than declared"
            ),
        })
}

/// Validates that `input` is a positive rank-4 `NHWC` tensor with a supported
/// activation dtype and channel width, returning `[batch, height, width, channels]`.
pub fn validate_metal_nhwc_norm_inputs(
    input: &MlxArray,
    expected_channels: usize,
    supported_widths: &[i32],
    kernel_label: &str,
) -> Result<[i32; 4], VaePrimitiveError> {
    if !is_supported_metal_activation_dtype(input.dtype()) {
        return Err(VaePrimitiveError::Geometry(format!(
            "{kernel_label} supports BFloat16 and Float32 activations"
        )));
    }
    let shape = input.shape();
    let expected_c = i32::try_from(expected_channels).map_err(|_| {
        VaePrimitiveError::Geometry(format!("{kernel_label} channel count overflow"))
    })?;
    if shape.len() != 4
        || shape[0] <= 0
        || shape[1] <= 0
        || shape[2] <= 0
        || shape[3] != expected_c
        || !supported_widths.contains(&expected_c)
    {
        return Err(VaePrimitiveError::Geometry(format!(
            "{kernel_label} expects NHWC with supported channels {expected_channels}, received {shape:?}"
        )));
    }
    Ok([shape[0], shape[1], shape[2], shape[3]])
}

/// Validates that `tensor` is a 1D `Float32` vector of length `expected_length`.
pub fn validate_metal_f32_vector(
    tensor: &MlxArray,
    expected_length: i32,
    role: &str,
    kernel_label: &str,
) -> Result<(), VaePrimitiveError> {
    if tensor.dtype() != MlxDtype::Float32 || tensor.shape() != [expected_length] {
        return Err(VaePrimitiveError::Geometry(format!(
            "{kernel_label} requires Float32 {role} of shape [{expected_length}]"
        )));
    }
    Ok(())
}

/// Applies optional `SiLU` to an FP32 affine-normalized activation and casts it
/// back to `target_dtype`.
pub fn finish_norm_with_optional_silu(
    runtime: &MlxRuntime,
    affine_float32: &MlxArray,
    target_dtype: MlxDtype,
    apply_silu: bool,
) -> Result<MlxArray, VaePrimitiveError> {
    if apply_silu {
        let activated = runtime.silu(affine_float32)?;
        Ok(runtime.astype(&activated, target_dtype)?)
    } else {
        Ok(runtime.astype(affine_float32, target_dtype)?)
    }
}
