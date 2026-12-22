//! Shared MLX VAE building blocks used across image-generation families
//! (`flux2-klein`, `qwen-image-21`, and future diffusion families; issue #3409).
//!
//! Keeps tensor-shape validation, channel-last 2D convolutions (both PyTorch
//! OIHW-transposed and native MLX OHWI layouts), and two-stage residual blocks
//! in one place while letting each family choose lazy graph execution or
//! per-stage evaluation to control peak wired memory.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Failure from a shared MLX VAE primitive: either a manifest/activation shape
/// mismatch or an underlying MLX runtime failure.
#[derive(Debug)]
pub enum VaePrimitiveError {
    Geometry(String),
    Mlx(MlxRuntimeError),
}

impl From<MlxRuntimeError> for VaePrimitiveError {
    fn from(runtime_error: MlxRuntimeError) -> Self {
        Self::Mlx(runtime_error)
    }
}

impl From<mlx_bridge::MlxCError> for VaePrimitiveError {
    fn from(captured_error: mlx_bridge::MlxCError) -> Self {
        Self::Mlx(MlxRuntimeError::from(captured_error))
    }
}

/// Controls whether VAE primitive operations stay lazy in one graph or
/// evaluate after each stage to keep peak full-resolution activation memory
/// under the wired-memory ceiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VaeEvaluationMode {
    Lazy,
    EvaluateEachStage,
}

impl VaeEvaluationMode {
    fn finish_stage(self, stage_output: &MlxArray) -> Result<(), VaePrimitiveError> {
        if self == Self::EvaluateEachStage {
            stage_output.evaluate()?;
        }
        Ok(())
    }
}

/// Converts a Rust tensor dimension into the `i32` MLX shape coordinate type.
pub fn dimension_as_i32(dimension: usize, role: &str) -> Result<i32, VaePrimitiveError> {
    i32::try_from(dimension)
        .map_err(|_| VaePrimitiveError::Geometry(format!("{role} exceeds the MLX integer range")))
}

/// Fails unless `tensor` has exactly `expected_shape`, naming `<prefix>.<tensor_role>`
/// in the diagnostic so manifest mismatches point directly to the offending weight.
pub fn validate_tensor_shape(
    prefix: &str,
    tensor_role: &str,
    tensor: &MlxArray,
    expected_shape: &[usize],
) -> Result<(), VaePrimitiveError> {
    let expected_i32 = expected_shape
        .iter()
        .map(|dimension| dimension_as_i32(*dimension, "expected tensor dimension"))
        .collect::<Result<Vec<_>, _>>()?;
    if tensor.shape() != expected_i32 {
        return Err(VaePrimitiveError::Geometry(format!(
            "{prefix}.{tensor_role} expected shape {expected_shape:?}, received {:?}",
            tensor.shape()
        )));
    }
    Ok(())
}

/// Channel-last (`NHWC`) 2D spatial or pointwise convolution storing `OHWI`
/// weights and per-output-channel bias.
#[derive(Debug)]
pub struct ChannelLastConv2d {
    weight: MlxArray,
    bias: MlxArray,
    padding: i32,
}

impl ChannelLastConv2d {
    /// Validates and wraps weights already stored in MLX `OHWI` layout
    /// (`[output_channels, kernel_edge, kernel_edge, input_channels]`).
    pub fn from_ohwi_tensors(
        weight: MlxArray,
        bias: MlxArray,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<Self, VaePrimitiveError> {
        validate_tensor_shape(
            prefix,
            "weight",
            &weight,
            &[output_channels, kernel_edge, kernel_edge, input_channels],
        )?;
        validate_tensor_shape(prefix, "bias", &bias, &[output_channels])?;
        Ok(Self {
            weight,
            bias,
            padding,
        })
    }

    /// Validates PyTorch `OIHW` weights and transposes them once to MLX `OHWI`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_oihw_tensors(
        runtime: &MlxRuntime,
        pytorch_weight: &MlxArray,
        bias: MlxArray,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<Self, VaePrimitiveError> {
        validate_tensor_shape(
            prefix,
            "weight",
            pytorch_weight,
            &[output_channels, input_channels, kernel_edge, kernel_edge],
        )?;
        validate_tensor_shape(prefix, "bias", &bias, &[output_channels])?;
        // PyTorch stores OIHW while MLX conv2d consumes OHWI.
        let weight = runtime.transpose_axes(pytorch_weight, &[0, 2, 3, 1])?;
        Ok(Self {
            weight,
            bias,
            padding,
        })
    }

    /// Reshapes a square `[channels, channels]` linear weight into a `1x1`
    /// pointwise `OHWI` convolution kernel.
    pub fn from_linear_as_pointwise(
        runtime: &MlxRuntime,
        linear_weight: &MlxArray,
        bias: MlxArray,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, VaePrimitiveError> {
        validate_tensor_shape(prefix, "weight", linear_weight, &[channels, channels])?;
        validate_tensor_shape(prefix, "bias", &bias, &[channels])?;
        let channels_i32 = dimension_as_i32(channels, "attention channel count")?;
        let weight = runtime.reshape(linear_weight, &[channels_i32, 1, 1, channels_i32])?;
        Ok(Self {
            weight,
            bias,
            padding: 0,
        })
    }

    /// Applies 2D convolution + bias over `NHWC` activations.
    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: &MlxArray,
        evaluation_mode: VaeEvaluationMode,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let convolution = runtime.conv2d(
            channel_last_input,
            &self.weight,
            [1, 1],
            [self.padding, self.padding],
            [1, 1],
            1,
        )?;
        evaluation_mode.finish_stage(&convolution)?;
        let biased_output = runtime.add(&convolution, &self.bias)?;
        evaluation_mode.finish_stage(&biased_output)?;
        Ok(biased_output)
    }
}

/// Family-specific channel normalization layer (GroupNorm, L2 RMSNorm, etc.)
/// plugged into [`VaeResnetBlock`].
pub trait VaeActivationNorm<Error> {
    fn forward(&self, runtime: &MlxRuntime, input: &MlxArray) -> Result<MlxArray, Error>;
}

/// Two-stage VAE residual block: `norm1 -> SiLU -> conv1 -> norm2 -> SiLU -> conv2 + shortcut(x)`.
#[derive(Debug)]
pub struct VaeResnetBlock<Norm> {
    norm1: Norm,
    conv1: ChannelLastConv2d,
    norm2: Norm,
    conv2: ChannelLastConv2d,
    shortcut: Option<ChannelLastConv2d>,
}

impl<Norm> VaeResnetBlock<Norm> {
    #[must_use]
    pub fn new(
        norm1: Norm,
        conv1: ChannelLastConv2d,
        norm2: Norm,
        conv2: ChannelLastConv2d,
        shortcut: Option<ChannelLastConv2d>,
    ) -> Self {
        Self {
            norm1,
            conv1,
            norm2,
            conv2,
            shortcut,
        }
    }

    /// Loads the two `(norm, 3x3 conv)` stages plus an optional `1x1` shortcut
    /// convolution when `input_channels != output_channels`.
    pub fn load_with<Error>(
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        mut load_norm: impl FnMut(&str, usize) -> Result<Norm, Error>,
        mut load_conv: impl FnMut(&str, usize, usize, usize, i32) -> Result<ChannelLastConv2d, Error>,
    ) -> Result<Self, Error> {
        let norm1 = load_norm(&format!("{prefix}.norm1"), input_channels)?;
        let conv1 = load_conv(
            &format!("{prefix}.conv1"),
            input_channels,
            output_channels,
            3,
            1,
        )?;
        let norm2 = load_norm(&format!("{prefix}.norm2"), output_channels)?;
        let conv2 = load_conv(
            &format!("{prefix}.conv2"),
            output_channels,
            output_channels,
            3,
            1,
        )?;
        let shortcut = (input_channels != output_channels)
            .then(|| {
                load_conv(
                    &format!("{prefix}.conv_shortcut"),
                    input_channels,
                    output_channels,
                    1,
                    0,
                )
            })
            .transpose()?;
        Ok(Self::new(norm1, conv1, norm2, conv2, shortcut))
    }

    /// Runs two `(norm -> SiLU -> conv)` stages and adds the optional `1x1`
    /// residual projection.
    pub fn forward<Error>(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        evaluation_mode: VaeEvaluationMode,
    ) -> Result<MlxArray, Error>
    where
        Norm: VaeActivationNorm<Error>,
        Error: From<VaePrimitiveError>,
    {
        let convolved1 =
            run_norm_silu_conv(&self.norm1, &self.conv1, runtime, input, evaluation_mode)?;
        let convolved2 = run_norm_silu_conv(
            &self.norm2,
            &self.conv2,
            runtime,
            &convolved1,
            evaluation_mode,
        )?;
        let residual_source = match &self.shortcut {
            Some(shortcut) => Some(shortcut.forward(runtime, input, evaluation_mode)?),
            None => None,
        };
        let residual_ref = residual_source.as_ref().unwrap_or(input);
        let residual_sum = runtime
            .add(&convolved2, residual_ref)
            .map_err(VaePrimitiveError::from)?;
        evaluation_mode.finish_stage(&residual_sum)?;
        Ok(residual_sum)
    }
}

fn run_norm_silu_conv<Norm, Error>(
    norm: &Norm,
    conv: &ChannelLastConv2d,
    runtime: &MlxRuntime,
    input: &MlxArray,
    evaluation_mode: VaeEvaluationMode,
) -> Result<MlxArray, Error>
where
    Norm: VaeActivationNorm<Error>,
    Error: From<VaePrimitiveError>,
{
    let normalized = norm.forward(runtime, input)?;
    evaluation_mode.finish_stage(&normalized)?;
    let activated = runtime.silu(&normalized).map_err(VaePrimitiveError::from)?;
    evaluation_mode.finish_stage(&activated)?;
    let convolved = conv.forward(runtime, &activated, evaluation_mode)?;
    Ok(convolved)
}

#[cfg(test)]
#[path = "mlx_vae_primitives_tests.rs"]
mod mlx_vae_primitives_tests;
