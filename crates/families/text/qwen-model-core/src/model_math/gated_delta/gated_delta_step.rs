//! Thin Qwen 3.5 wrapper around `model_primitives::gated_delta::gated_delta_step`
//! that preserves the family `TextExecutionError` surface for convolution weights.

use mlx_bridge::MlxArray;
pub use model_primitives::gated_delta::gated_delta_step::{
    evaluate_linear_attention_section, gated_delta_error, qwen3_5_gated_delta_step,
};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

/// Ensures the depthwise conv1d weight is in MLX `[output, kernel, input]` layout.
pub fn normalize_linear_attention_convolution_weight(
    runtime: &MlxRuntime,
    convolution_weight: &MlxArray,
    output_channel_count: i32,
    convolution_kernel_width: i32,
) -> Result<MlxArray, TextExecutionError> {
    let execution_shape = [output_channel_count, convolution_kernel_width, 1];
    let published_pytorch_shape = [output_channel_count, 1, convolution_kernel_width];
    let actual_weight_shape = convolution_weight.shape();
    if actual_weight_shape == execution_shape {
        return Ok(convolution_weight.retain()?);
    }
    if actual_weight_shape == published_pytorch_shape {
        // MLX stores Conv1d weights as [output, kernel, input]; the published
        // PyTorch layout is [output, input, kernel]. This axis permutation
        // preserves every value and restores the layout consumed by both the
        // standard and fused convolution paths.
        return Ok(runtime.transpose_axes(convolution_weight, &[0, 2, 1])?);
    }
    Err(TextExecutionError::InvalidTensor {
        tensor_name: "linear_attention.conv1d.weight".to_owned(),
        description: "convolution weight shape is neither the MLX nor published PyTorch layout",
    })
}
