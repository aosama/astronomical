//! Residual up block: three residual stages, then nearest 2x upsampling with a
//! fused `QwenImage21DupUp3D` channel-shuffle shortcut (#3536).

use std::rc::Rc;

use image_generation::mlx_vae_primitives::{
    ChannelLastConv2d, VaeEvaluationMode, VaeLayerLoader, load_three_stage_resnets,
    nearest_2x_spatial_upsample,
};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::QwenImage21VaeError;
use super::fused_vae_kernels::{DupUp3dParameters, QwenImage21VaeKernels};
use super::resnet::{QwenImage21VaeLayerLoader, QwenImage21VaeResnetBlock};
use super::tensor_shape;

const SPATIAL_UPSAMPLE_FACTOR: usize = 2;

#[derive(Debug)]
pub(super) struct QwenImage21VaeDupUpShortcut {
    parameters: DupUp3dParameters,
    temporal_factor: usize,
}

impl QwenImage21VaeDupUpShortcut {
    pub(super) fn load(
        input_channels: usize,
        output_channels: usize,
        temporal_upsample: bool,
    ) -> Result<Self, QwenImage21VaeError> {
        let temporal_factor = if temporal_upsample { 2 } else { 1 };
        let factor = temporal_factor * SPATIAL_UPSAMPLE_FACTOR * SPATIAL_UPSAMPLE_FACTOR;
        if !(output_channels * factor).is_multiple_of(input_channels) {
            return Err(QwenImage21VaeError::invalid_geometry(format!(
                "dup-up shortcut needs {output_channels} * {factor} to divide by {input_channels}"
            )));
        }
        let channel_repeats = output_channels * factor / input_channels;
        Ok(Self {
            parameters: DupUp3dParameters {
                output_channels: tensor_shape::as_i32(output_channels, "dup-up output channels")?,
                factor: tensor_shape::as_i32(factor, "dup-up factor")?,
                temporal_offset: tensor_shape::as_i32(
                    (temporal_factor - 1) * 4,
                    "dup-up temporal offset",
                )?,
                channel_repeats: tensor_shape::as_i32(channel_repeats, "dup-up channel repeats")?,
            },
            temporal_factor,
        })
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        kernels: &QwenImage21VaeKernels,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        if kernels.is_metal_available() {
            return kernels.dup_up_3d(runtime, input, self.parameters);
        }
        let temporal_factor = tensor_shape::as_i32(self.temporal_factor, "dup-up temporal factor")?;
        composed_dup_up_3d_fallback(
            runtime,
            input,
            self.parameters.output_channels,
            temporal_factor,
            self.parameters.channel_repeats,
        )
    }
}

pub(super) fn composed_dup_up_3d_fallback(
    runtime: &MlxRuntime,
    input: &MlxArray,
    output_channels: i32,
    temporal_factor: i32,
    repeats: i32,
) -> Result<MlxArray, QwenImage21VaeError> {
    let shape = input.shape();
    let (batch, height, width, input_channels) = (shape[0], shape[1], shape[2], shape[3]);
    let column = runtime.reshape(input, &[batch, height, width, input_channels, 1])?;
    let replicated =
        runtime.broadcast_to(&column, &[batch, height, width, input_channels, repeats])?;
    let interleaved = runtime.reshape(
        &replicated,
        &[batch, height, width, input_channels * repeats],
    )?;
    let factored = runtime.reshape(
        &interleaved,
        &[batch, height, width, output_channels, temporal_factor, 2, 2],
    )?;
    let kept_temporal_slot = runtime.slice(
        &factored,
        &[0, 0, 0, 0, temporal_factor - 1, 0, 0],
        &[batch, height, width, output_channels, temporal_factor, 2, 2],
        &[1, 1, 1, 1, 1, 1, 1],
    )?;
    let frame = runtime.reshape(
        &kept_temporal_slot,
        &[batch, height, width, output_channels, 2, 2],
    )?;
    let arranged = runtime.transpose_axes(&frame, &[0, 1, 4, 2, 5, 3])?;
    Ok(runtime.reshape(&arranged, &[batch, height * 2, width * 2, output_channels])?)
}

#[derive(Debug)]
pub(super) struct QwenImage21VaeResidualUpBlock {
    output_channels: i32,
    kernels: Rc<QwenImage21VaeKernels>,
    resnets: [QwenImage21VaeResnetBlock; 3],
    upsampler: Option<ChannelLastConv2d>,
    shortcut: Option<QwenImage21VaeDupUpShortcut>,
}

impl QwenImage21VaeResidualUpBlock {
    pub(super) fn load(
        loader: &QwenImage21VaeLayerLoader<'_>,
        block_index: usize,
        input_channels: usize,
        output_channels: usize,
        temporal_upsample: bool,
        has_upsampler: bool,
    ) -> Result<Self, QwenImage21VaeError> {
        let block_prefix = format!("decoder.up_blocks.{block_index}");
        let resnets = load_three_stage_resnets(
            &block_prefix,
            input_channels,
            output_channels,
            |resnet_prefix, stage_in, stage_out| {
                QwenImage21VaeResnetBlock::load(loader, resnet_prefix, stage_in, stage_out)
            },
        )?;
        let upsampler = has_upsampler
            .then(|| {
                loader.load_conv(
                    &format!("{block_prefix}.upsampler.resample.1"),
                    output_channels,
                    output_channels,
                    3,
                    1,
                )
            })
            .transpose()?;
        let shortcut = has_upsampler
            .then(|| {
                QwenImage21VaeDupUpShortcut::load(
                    input_channels,
                    output_channels,
                    temporal_upsample,
                )
            })
            .transpose()?;
        Ok(Self {
            output_channels: tensor_shape::as_i32(output_channels, "up-block output channels")?,
            kernels: loader.kernels(),
            resnets,
            upsampler,
            shortcut,
        })
    }

    pub(super) fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        if self.shortcut.is_some() != self.upsampler.is_some() {
            return Err(QwenImage21VaeError::invalid_geometry(
                "up block requires the upsampler and its shortcut together",
            ));
        }
        let mut hidden = self.resnets[0].forward(runtime, input, VaeEvaluationMode::Lazy)?;
        hidden = self.resnets[1].forward(runtime, &hidden, VaeEvaluationMode::Lazy)?;
        hidden = self.resnets[2].forward(runtime, &hidden, VaeEvaluationMode::Lazy)?;
        let shortcut = match &self.shortcut {
            Some(dup_up) => Some(dup_up.forward(runtime, &self.kernels, input)?),
            None => None,
        };
        if let Some(upsampler) = &self.upsampler {
            let repeated =
                upsample_nearest_2x(runtime, &self.kernels, &hidden, self.output_channels)?;
            hidden = upsampler.forward(runtime, &repeated, VaeEvaluationMode::Lazy)?;
        }
        match shortcut {
            Some(projected) => Ok(runtime.add(&hidden, &projected)?),
            None => Ok(hidden),
        }
    }
}

fn upsample_nearest_2x(
    runtime: &MlxRuntime,
    kernels: &QwenImage21VaeKernels,
    hidden: &MlxArray,
    channels: i32,
) -> Result<MlxArray, QwenImage21VaeError> {
    if kernels.is_metal_available() {
        // `(oc * 4 + intra_tile) / 4 == oc` for `intra_tile in 0..4`, so `dup_up_3d`
        // performs single-pass nearest-2x spatial upsampling without `repeat_axis`'s
        // intermediate half-upsampled `[B, 2H, W, C]` buffer.
        return kernels.dup_up_3d(
            runtime,
            hidden,
            DupUp3dParameters {
                output_channels: channels,
                factor: 4,
                temporal_offset: 0,
                channel_repeats: 4,
            },
        );
    }
    Ok(nearest_2x_spatial_upsample(
        runtime,
        hidden,
        VaeEvaluationMode::Lazy,
    )?)
}
