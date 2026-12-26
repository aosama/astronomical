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
/// evaluate after every primitive stage.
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

/// Validates that `input` is a rank-4 `NHWC` tensor with `expected_channels`
/// in axis 3 and returns its `[batch, height, width, channels]` shape.
pub fn validate_nhwc_channels(
    input: &MlxArray,
    expected_channels: usize,
    layer_label: &str,
) -> Result<[i32; 4], VaePrimitiveError> {
    let shape = input.shape();
    let expected_channels_i32 =
        dimension_as_i32(expected_channels, &format!("{layer_label} channels"))?;
    if shape.len() != 4 || shape[3] != expected_channels_i32 {
        return Err(VaePrimitiveError::Geometry(format!(
            "{layer_label} expected NHWC channels {expected_channels}, received {shape:?}"
        )));
    }
    Ok([shape[0], shape[1], shape[2], shape[3]])
}

/// Applies single-head scaled dot-product self-attention across the `H * W`
/// spatial positions of an `NHWC` tensor, returning an `NHWC` tensor of the
/// same `shape`.
pub fn apply_single_head_spatial_attention(
    runtime: &MlxRuntime,
    query: &MlxArray,
    key: &MlxArray,
    value: &MlxArray,
    shape: [i32; 4],
    channels: usize,
) -> Result<MlxArray, VaePrimitiveError> {
    let [batch, height, width, channels_i32] = shape;
    let sequence_length = height
        .checked_mul(width)
        .ok_or_else(|| VaePrimitiveError::Geometry("attention sequence overflow".to_owned()))?;
    let reshape_single_head = |projection: &MlxArray| -> Result<MlxArray, VaePrimitiveError> {
        let tokens = runtime.reshape(projection, &[batch, sequence_length, 1, channels_i32])?;
        Ok(runtime.transpose_axes(&tokens, &[0, 2, 1, 3])?)
    };
    let query_heads = reshape_single_head(query)?;
    let key_heads = reshape_single_head(key)?;
    let value_heads = reshape_single_head(value)?;
    let channels_float = f32::from(u16::try_from(channels).map_err(|_| {
        VaePrimitiveError::Geometry("attention channels exceed exact f32 range".to_owned())
    })?);
    let attended_heads = runtime.scaled_dot_product_attention(
        &query_heads,
        &key_heads,
        &value_heads,
        1.0 / channels_float.sqrt(),
    )?;
    let attended_sequence = runtime.transpose_axes(&attended_heads, &[0, 2, 1, 3])?;
    Ok(runtime.reshape(&attended_sequence, &[batch, height, width, channels_i32])?)
}

/// Doubles the height and width axes of an `NHWC` feature map via
/// nearest-neighbor replication.
pub fn nearest_2x_spatial_upsample(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    evaluation_mode: VaeEvaluationMode,
) -> Result<MlxArray, VaePrimitiveError> {
    let repeated_rows = runtime.repeat_axis(hidden_states, 2, 1)?;
    evaluation_mode.finish_stage(&repeated_rows)?;
    let repeated_pixels = runtime.repeat_axis(&repeated_rows, 2, 2)?;
    evaluation_mode.finish_stage(&repeated_pixels)?;
    Ok(repeated_pixels)
}

/// Loads the three residual stages of a standard decoder up-block where stage
/// `0` transitions from `input_channels` to `output_channels` and stages `1`
/// and `2` keep `output_channels`.
pub fn load_three_stage_resnets<Block, Error>(
    block_prefix: &str,
    input_channels: usize,
    output_channels: usize,
    mut load_resnet: impl FnMut(&str, usize, usize) -> Result<Block, Error>,
) -> Result<[Block; 3], Error> {
    Ok([
        load_resnet(
            &format!("{block_prefix}.resnets.0"),
            input_channels,
            output_channels,
        )?,
        load_resnet(
            &format!("{block_prefix}.resnets.1"),
            output_channels,
            output_channels,
        )?,
        load_resnet(
            &format!("{block_prefix}.resnets.2"),
            output_channels,
            output_channels,
        )?,
    ])
}

/// Implements `From<mlx_bridge::MlxCError>` and `From<VaePrimitiveError>` for
/// a family VAE error enum whose geometry variant takes a `String` field and
/// whose runtime variant wraps `MlxRuntimeError`.
#[macro_export]
macro_rules! impl_vae_primitive_error_conversions {
    ($error_type:ty, $geometry_variant:ident { $geometry_field:ident }, $mlx_variant:ident) => {
        impl From<mlx_bridge::MlxCError> for $error_type {
            fn from(captured_error: mlx_bridge::MlxCError) -> Self {
                runtime_integration::MlxRuntimeError::from(captured_error).into()
            }
        }

        impl From<$crate::mlx_vae_primitives::VaePrimitiveError> for $error_type {
            fn from(primitive_error: $crate::mlx_vae_primitives::VaePrimitiveError) -> Self {
                match primitive_error {
                    $crate::mlx_vae_primitives::VaePrimitiveError::Geometry(reason) => {
                        Self::$geometry_variant {
                            $geometry_field: reason,
                        }
                    }
                    $crate::mlx_vae_primitives::VaePrimitiveError::Mlx(runtime_error) => {
                        Self::$mlx_variant(runtime_error)
                    }
                }
            }
        }
    };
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

    /// Runs the raw `conv2d` op without bias or evaluation so strip helpers
    /// share the exact kernel parameters with `forward`.
    pub(super) fn conv2d_raw(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: &MlxArray,
    ) -> Result<MlxArray, VaePrimitiveError> {
        Ok(runtime.conv2d(
            channel_last_input,
            &self.weight,
            [1, 1],
            [self.padding, self.padding],
            [1, 1],
            1,
        )?)
    }

    /// Applies 2D convolution + bias over `NHWC` activations.
    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        channel_last_input: &MlxArray,
        evaluation_mode: VaeEvaluationMode,
    ) -> Result<MlxArray, VaePrimitiveError> {
        let convolution = self.conv2d_raw(runtime, channel_last_input)?;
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

    /// Fused `SiLU(norm(input))` hook for families with a single-pass Metal
    /// norm+activation shader; defaults to `self.forward` followed by `runtime.silu`.
    fn forward_with_silu(&self, runtime: &MlxRuntime, input: &MlxArray) -> Result<MlxArray, Error>
    where
        Error: From<VaePrimitiveError>,
    {
        let normalized = self.forward(runtime, input)?;
        runtime
            .silu(&normalized)
            .map_err(VaePrimitiveError::from)
            .map_err(Error::from)
    }
}

/// Family-specific weight loader for VAE normalization and convolution layers.
pub trait VaeLayerLoader {
    type Norm;
    type Error: From<VaePrimitiveError>;

    fn load_norm(&self, prefix: &str, channels: usize) -> Result<Self::Norm, Self::Error>;

    fn load_conv(
        &self,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
        kernel_edge: usize,
        padding: i32,
    ) -> Result<ChannelLastConv2d, Self::Error>;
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
    /// convolution using a family [`VaeLayerLoader`].
    pub fn load<Loader: VaeLayerLoader<Norm = Norm>>(
        loader: &Loader,
        prefix: &str,
        input_channels: usize,
        output_channels: usize,
    ) -> Result<Self, Loader::Error> {
        Self::load_with(
            prefix,
            input_channels,
            output_channels,
            |norm_prefix, channels| loader.load_norm(norm_prefix, channels),
            |conv_prefix, conv_input_channels, conv_output_channels, kernel_edge, padding| {
                loader.load_conv(
                    conv_prefix,
                    conv_input_channels,
                    conv_output_channels,
                    kernel_edge,
                    padding,
                )
            },
        )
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

/// Three residual stages followed by optional nearest-2x spatial upsampling
/// and a `3x3` convolution.
#[derive(Debug)]
pub struct VaeUpBlock<Norm> {
    resnets: [VaeResnetBlock<Norm>; 3],
    upsampler: Option<ChannelLastConv2d>,
}

impl<Norm> VaeUpBlock<Norm> {
    /// Loads the three residual stages and optional `3x3` upsampler convolution
    /// at `{block_prefix}.{upsampler_relative_suffix}`.
    pub fn load<Loader: VaeLayerLoader<Norm = Norm>>(
        loader: &Loader,
        block_index: usize,
        input_channels: usize,
        output_channels: usize,
        upsampler_relative_suffix: Option<&str>,
    ) -> Result<Self, Loader::Error> {
        let block_prefix = format!("decoder.up_blocks.{block_index}");
        let resnets = load_three_stage_resnets(
            &block_prefix,
            input_channels,
            output_channels,
            |resnet_prefix, stage_input_channels, stage_output_channels| {
                VaeResnetBlock::load(
                    loader,
                    resnet_prefix,
                    stage_input_channels,
                    stage_output_channels,
                )
            },
        )?;
        let upsampler = upsampler_relative_suffix
            .map(|suffix| {
                loader.load_conv(
                    &format!("{block_prefix}.{suffix}"),
                    output_channels,
                    output_channels,
                    3,
                    1,
                )
            })
            .transpose()?;
        Ok(Self { resnets, upsampler })
    }

    #[must_use]
    pub const fn has_upsampler(&self) -> bool {
        self.upsampler.is_some()
    }

    /// Runs the three residual stages and optional nearest-2x upsample + conv.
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
        let mut hidden_states = self.resnets[0].forward(runtime, input, evaluation_mode)?;
        hidden_states = self.resnets[1].forward(runtime, &hidden_states, evaluation_mode)?;
        hidden_states = self.resnets[2].forward(runtime, &hidden_states, evaluation_mode)?;
        if let Some(upsampler) = &self.upsampler {
            let repeated_pixels =
                nearest_2x_spatial_upsample(runtime, &hidden_states, evaluation_mode)?;
            hidden_states = upsampler.forward(runtime, &repeated_pixels, evaluation_mode)?;
        }
        Ok(hidden_states)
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
    let activated = if evaluation_mode == VaeEvaluationMode::Lazy {
        norm.forward_with_silu(runtime, input)?
    } else {
        let normalized = norm.forward(runtime, input)?;
        evaluation_mode.finish_stage(&normalized)?;
        let activated = runtime.silu(&normalized).map_err(VaePrimitiveError::from)?;
        evaluation_mode.finish_stage(&activated)?;
        activated
    };
    conv.forward(runtime, &activated, evaluation_mode)
        .map_err(Error::from)
}

/// Implements `VaeActivationNorm` for a family normalization layer exposing
/// `fn apply(&self, runtime: &MlxRuntime, input: &MlxArray, apply_silu: bool)`.
#[macro_export]
macro_rules! impl_vae_activation_norm_from_apply {
    ($norm_type:ty, $error_type:ty) => {
        impl $crate::mlx_vae_primitives::VaeActivationNorm<$error_type> for $norm_type {
            fn forward(
                &self,
                runtime: &runtime_integration::MlxRuntime,
                input: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $error_type> {
                self.apply(runtime, input, false)
            }

            fn forward_with_silu(
                &self,
                runtime: &runtime_integration::MlxRuntime,
                input: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $error_type> {
                self.apply(runtime, input, true)
            }
        }
    };
}

/// Implements `into_inner` and lazy `forward` for a family newtype wrapping
/// [`ChannelLastConv2d`] in `.0`.
#[macro_export]
macro_rules! impl_lazy_channel_last_conv_methods {
    ($conv_type:ty, $error_type:ty) => {
        impl $conv_type {
            pub(super) fn into_inner(self) -> $crate::mlx_vae_primitives::ChannelLastConv2d {
                self.0
            }

            pub(super) fn forward(
                &self,
                runtime: &runtime_integration::MlxRuntime,
                channel_last_input: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, $error_type> {
                Ok(self.0.forward(
                    runtime,
                    channel_last_input,
                    $crate::mlx_vae_primitives::VaeEvaluationMode::Lazy,
                )?)
            }
        }
    };
}

#[path = "mlx_vae_metal_helpers.rs"]
mod mlx_vae_metal_helpers;
pub use mlx_vae_metal_helpers::{
    VaeMetalKernelPair, dispatch_nhwc_norm_apply_kernel, finish_norm_with_optional_silu,
    is_metal_backend_available, is_supported_metal_activation_dtype, pop_metal_output,
    validate_metal_f32_vector, validate_metal_nhwc_norm_inputs,
};

#[path = "mlx_vae_strip_conv.rs"]
mod mlx_vae_strip_conv;

#[cfg(test)]
#[path = "mlx_vae_primitives_tests.rs"]
mod mlx_vae_primitives_tests;
