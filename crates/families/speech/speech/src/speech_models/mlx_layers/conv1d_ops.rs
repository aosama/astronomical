//! Unbatched `[length, channels]` MLX 1D convolution execution shared by
//! speech families (`kokoro` symmetric padding and `phonon` causal padding).
//!
//! Each family still owns its padding and output-length policy; this module
//! holds only the batch-axis wrapping, MLX operator call, and optional bias
//! addition they execute identically.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use crate::speech_models::speech_model_error::SpeechModelError;

/// Sliding parameters for an unbatched 1D convolution or transposed convolution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnbatchedConv1dGeometry {
    pub stride: i32,
    pub padding: i32,
    pub dilation: i32,
    pub groups: i32,
}

/// Adds `bias` when present, returning an owned handle to `tensor` otherwise.
pub fn add_optional_bias(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    bias: Option<&MlxArray>,
) -> Result<MlxArray, SpeechModelError> {
    match bias {
        Some(bias_array) => Ok(runtime.add(tensor, bias_array)?),
        None => Ok(tensor.retain()?),
    }
}

/// Applies a 1D convolution to a `[length, channels]` activation matrix with
/// optional bias addition.
pub fn apply_unbatched_conv1d(
    runtime: &MlxRuntime,
    input: &MlxArray,
    weight: &MlxArray,
    bias: Option<&MlxArray>,
    geometry: UnbatchedConv1dGeometry,
) -> Result<MlxArray, SpeechModelError> {
    let batched_input = runtime.expand_dims(input, 0)?;
    let convolved = runtime.conv1d(
        &batched_input,
        weight,
        geometry.stride,
        geometry.padding,
        geometry.dilation,
        geometry.groups,
    )?;
    let unbatched = runtime.squeeze_axis(&convolved, 0)?;
    add_optional_bias(runtime, &unbatched, bias)
}

/// Applies a transposed 1D convolution to a `[length, channels]` activation
/// matrix, returning the unbatched `[upsampled_length, out_channels]` output
/// before any family-specific trimming or bias addition.
pub fn apply_unbatched_conv_transpose1d(
    runtime: &MlxRuntime,
    input: &MlxArray,
    weight: &MlxArray,
    geometry: UnbatchedConv1dGeometry,
    output_padding: i32,
) -> Result<MlxArray, SpeechModelError> {
    let batched_input = runtime.expand_dims(input, 0)?;
    let upsampled = runtime.conv_transpose1d(
        &batched_input,
        weight,
        geometry.stride,
        geometry.padding,
        geometry.dilation,
        output_padding,
        geometry.groups,
    )?;
    Ok(runtime.squeeze_axis(&upsampled, 0)?)
}
