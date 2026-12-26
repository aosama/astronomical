//! Complete native MLX Qwen-Image-2.1 VAE decoder.
//!
//! Port of `AutoencoderKLQwenImage21` + `QwenImage21Decoder3d` executing 16-bit
//! `BFloat16` spatial convolutions with FP32-accumulated fused Metal L2-RMSNorm +
//! `SiLU` and single-pass `DupUp3D` shortcuts under stage-bounded evaluation (#3536).

use std::fs::File;
use std::rc::Rc;

use image_generation::mlx_vae_primitives::{VaeActivationNorm, VaeLayerLoader};
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;
use super::convolution::QwenImage21VaeSpatialConv;
use super::decode_stages::{DecodeAdvance, DecodeStage, DecodeState};
use super::fused_vae_kernels::QwenImage21VaeKernels;
use super::latent_geometry::{
    QWEN_IMAGE_21_LATENT_CHANNEL_COUNT, QWEN_IMAGE_21_OUTPUT_CHANNEL_COUNT,
};
use super::mid_block::QwenImage21VaeMidBlock;
use super::resnet::QwenImage21VaeLayerLoader;
use super::rms_norm::QwenImage21VaeRmsNorm;
use super::tensor_shape;
use super::up_block::QwenImage21VaeResidualUpBlock;

const LATENT_CHANNEL_COUNT: usize = QWEN_IMAGE_21_LATENT_CHANNEL_COUNT;
const OUTPUT_CHANNEL_COUNT: usize = QWEN_IMAGE_21_OUTPUT_CHANNEL_COUNT;
const MIDDLE_CHANNEL_COUNT: usize = 1152;
const OUTPUT_HEAD_CHANNEL_COUNT: usize = 144;
const UP_BLOCK_CHANNELS: [(usize, usize); 5] = [
    (1152, 1152),
    (1152, 1152),
    (1152, 576),
    (576, 288),
    (288, 144),
];
const UP_BLOCK_TEMPORAL_UPSAMPLE: [bool; 5] = [true, true, true, false, false];

#[allow(clippy::approx_constant)]
const LATENTS_MEAN: [f32; LATENT_CHANNEL_COUNT] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.651,
    0.2732, 0.7562, -0.6163, -1.0277, 3.8363, 2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391,
    -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342,
    -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.368,
    0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162,
    1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];
const LATENTS_STD: [f32; LATENT_CHANNEL_COUNT] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65, 3.9308, 3.0904,
    2.8778, 3.7675, 3.732, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467, 3.9037, 3.2947, 5.077, 3.5075,
    3.27, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959, 3.8747, 3.7608, 3.5735, 3.149,
    3.7662, 3.6746, 3.4563, 3.8161,
];

#[derive(Debug)]
pub struct QwenImage21VaeDecoder {
    latents_mean: MlxArray,
    latents_std: MlxArray,
    post_quant_conv: QwenImage21VaeSpatialConv,
    convolution_input: QwenImage21VaeSpatialConv,
    mid_block: QwenImage21VaeMidBlock,
    up_blocks: [QwenImage21VaeResidualUpBlock; 5],
    output_norm: QwenImage21VaeRmsNorm,
    output_convolution: QwenImage21VaeSpatialConv,
}

impl QwenImage21VaeDecoder {
    pub fn load(runtime: &MlxRuntime, vae_weights_file: File) -> Result<Self, QwenImage21VaeError> {
        let mut attribution = PerformanceAttribution::disabled();
        Self::load_with_performance_attribution(runtime, vae_weights_file, &mut attribution)
    }

    pub fn load_with_performance_attribution(
        runtime: &MlxRuntime,
        vae_weights_file: File,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Self, QwenImage21VaeError> {
        let file_read_metrics = performance_attribution.positional_file_read_metrics();
        let tensors = performance_attribution
            .measure_operation(PerformanceOperation::ImageVaeComponentMapping, |_| {
                runtime.load_safetensors(vae_weights_file, file_read_metrics)
            })?;
        performance_attribution
            .measure_operation(PerformanceOperation::ImageVaeComponentLoading, |_| {
                Self::bind(runtime, &tensors)
            })
    }

    fn bind(runtime: &MlxRuntime, tensors: &MlxSafetensors) -> Result<Self, QwenImage21VaeError> {
        let kernels = Rc::new(QwenImage21VaeKernels::declare()?);
        let loader = QwenImage21VaeLayerLoader::new(runtime, tensors, kernels);
        let (latents_mean, latents_std) = Self::load_latent_statistics(runtime)?;
        let up_blocks = Self::load_up_blocks(&loader)?;
        Ok(Self {
            latents_mean,
            latents_std,
            post_quant_conv: QwenImage21VaeSpatialConv::load(
                loader.runtime(),
                loader.tensors(),
                "post_quant_conv",
                LATENT_CHANNEL_COUNT,
                LATENT_CHANNEL_COUNT,
                1,
                0,
            )?,
            convolution_input: QwenImage21VaeSpatialConv::load(
                loader.runtime(),
                loader.tensors(),
                "decoder.conv_in",
                LATENT_CHANNEL_COUNT,
                MIDDLE_CHANNEL_COUNT,
                3,
                1,
            )?,
            mid_block: QwenImage21VaeMidBlock::load(
                &loader,
                "decoder.mid_block",
                MIDDLE_CHANNEL_COUNT,
            )?,
            up_blocks,
            output_norm: loader.load_norm("decoder.norm_out", OUTPUT_HEAD_CHANNEL_COUNT)?,
            output_convolution: QwenImage21VaeSpatialConv::load(
                loader.runtime(),
                loader.tensors(),
                "decoder.conv_out",
                OUTPUT_HEAD_CHANNEL_COUNT,
                OUTPUT_CHANNEL_COUNT,
                3,
                1,
            )?,
        })
    }

    fn load_latent_statistics(
        runtime: &MlxRuntime,
    ) -> Result<(MlxArray, MlxArray), QwenImage21VaeError> {
        let width = tensor_shape::as_i32(LATENT_CHANNEL_COUNT, "latent statistics width")?;
        let latents_mean = runtime.array_from_f32(&LATENTS_MEAN, &[width])?;
        let latents_std = runtime.array_from_f32(&LATENTS_STD, &[width])?;
        runtime.evaluate_arrays(&[&latents_mean, &latents_std])?;
        Ok((latents_mean, latents_std))
    }

    fn load_up_blocks(
        loader: &QwenImage21VaeLayerLoader<'_>,
    ) -> Result<[QwenImage21VaeResidualUpBlock; 5], QwenImage21VaeError> {
        let up_blocks = UP_BLOCK_CHANNELS
            .iter()
            .enumerate()
            .map(|(block_index, &(input_channels, output_channels))| {
                let temporal_upsample = UP_BLOCK_TEMPORAL_UPSAMPLE[block_index];
                let has_upsampler = block_index + 1 < UP_BLOCK_CHANNELS.len();
                QwenImage21VaeResidualUpBlock::load(
                    loader,
                    block_index,
                    input_channels,
                    output_channels,
                    temporal_upsample,
                    has_upsampler,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        up_blocks.try_into().map_err(|_| {
            QwenImage21VaeError::invalid_geometry("the decoder needs exactly five up blocks")
        })
    }

    fn denormalize_latents_to_bf16(
        &self,
        runtime: &MlxRuntime,
        normalized_latents: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        validate_latent_shape(normalized_latents)?;
        let latents_f32 = runtime.astype(normalized_latents, MlxDtype::Float32)?;
        let scaled = runtime.multiply(&latents_f32, &self.latents_std)?;
        let denormalized = runtime.add(&scaled, &self.latents_mean)?;
        Ok(runtime.astype(&denormalized, MlxDtype::BFloat16)?)
    }

    /// Decodes normalized latents `[B, H, W, 64]` into clamped Float32 RGBA pixels
    /// `[B, H * 16, W * 16, 4]`.
    pub fn decode_image_latents(
        &self,
        runtime: &MlxRuntime,
        normalized_latents: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        let mut attribution = PerformanceAttribution::disabled();
        self.decode_image_latents_with_performance_attribution(
            runtime,
            normalized_latents,
            &mut attribution,
        )
    }

    /// Decodes normalized latents `[1, H, W, 64]` and converts the first three RGB
    /// channels to packed `u8` bytes on the GPU (`3 MiB` host transfer at `1024x1024`
    /// instead of `16 MiB` `f32` RGBA + CPU conversion).
    pub fn decode_image_latents_to_rgb8(
        &self,
        runtime: &MlxRuntime,
        normalized_latents: &MlxArray,
    ) -> Result<Vec<u8>, QwenImage21VaeError> {
        let mut attribution = PerformanceAttribution::disabled();
        let raw_bf16 =
            self.decode_to_unclamped_bf16(runtime, normalized_latents, &mut attribution)?;
        let shape = raw_bf16.shape();
        let rgb_bf16 = runtime.slice(
            &raw_bf16,
            &[0, 0, 0, 0],
            &[shape[0], shape[1], shape[2], 3],
            &[1, 1, 1, 1],
        )?;
        let rgb_f32 = runtime.astype(&rgb_bf16, MlxDtype::Float32)?;
        let unit = runtime.full(&[], 1.0, MlxDtype::Float32)?;
        let shifted = runtime.add(&rgb_f32, &unit)?;
        let scaled = runtime.multiply_scalar(&shifted, 127.5)?;
        let clamped = runtime.clip(&scaled, 0.0, 255.0)?;
        let rgb_u8 = runtime.astype(&clamped, MlxDtype::UInt8)?;
        Ok(runtime.copy_u8_values(&rgb_u8)?)
    }

    pub fn decode_image_latents_with_performance_attribution(
        &self,
        runtime: &MlxRuntime,
        normalized_latents: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        let unclamped =
            self.decode_to_unclamped_bf16(runtime, normalized_latents, performance_attribution)?;
        let f32_pixels = runtime.astype(&unclamped, MlxDtype::Float32)?;
        let clamped = runtime.clip(&f32_pixels, -1.0, 1.0)?;
        performance_attribution.measure_operation(
            PerformanceOperation::ImageVaeDecodeSynchronizationWait,
            |_| clamped.evaluate(),
        )?;
        Ok(clamped)
    }

    fn decode_to_unclamped_bf16(
        &self,
        runtime: &MlxRuntime,
        normalized_latents: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        let post_quant = performance_attribution.measure_operation(
            PerformanceOperation::ImageVaeCompleteDecodeGraphConstruction,
            |_| {
                let denormalized = self.denormalize_latents_to_bf16(runtime, normalized_latents)?;
                self.post_quant_conv.forward(runtime, &denormalized)
            },
        )?;
        performance_attribution.measure_operation(
            PerformanceOperation::ImageVaeDecodeSynchronizationWait,
            |_| post_quant.evaluate(),
        )?;
        let mut state = DecodeState {
            hidden_states: post_quant,
            next_stage: DecodeStage::ConvolutionInput,
        };
        loop {
            match self.advance_decode_with_performance_attribution(
                runtime,
                state,
                performance_attribution,
            )? {
                DecodeAdvance::Decoding(next_state) => state = next_state,
                DecodeAdvance::PixelsReady(decoded_pixels) => return Ok(decoded_pixels),
            }
        }
    }

    fn advance_decode_with_performance_attribution(
        &self,
        runtime: &MlxRuntime,
        state: DecodeState,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<DecodeAdvance, QwenImage21VaeError> {
        let DecodeState {
            hidden_states,
            next_stage,
        } = state;
        let advanced = performance_attribution.measure_operation(
            PerformanceOperation::ImageVaeCompleteDecodeGraphConstruction,
            |_| self.run_decode_stage(runtime, &hidden_states, next_stage),
        )?;
        performance_attribution.measure_operation(
            PerformanceOperation::ImageVaeDecodeSynchronizationWait,
            |_| advanced.evaluate(),
        )?;
        match next_stage.next(self.up_blocks.len()) {
            Some(next_stage) => Ok(DecodeAdvance::Decoding(DecodeState {
                hidden_states: advanced,
                next_stage,
            })),
            None => Ok(DecodeAdvance::PixelsReady(advanced)),
        }
    }

    fn forward_output_head(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        let activated = self.output_norm.forward_with_silu(runtime, hidden_states)?;
        self.output_convolution.forward(runtime, &activated)
    }

    fn run_decode_stage(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        next_stage: DecodeStage,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        match next_stage {
            DecodeStage::ConvolutionInput => self.convolution_input.forward(runtime, hidden_states),
            DecodeStage::MiddleResnetBeforeAttention => self
                .mid_block
                .forward_resnet_before_attention(runtime, hidden_states),
            DecodeStage::MiddleAttention => {
                self.mid_block.forward_attention(runtime, hidden_states)
            }
            DecodeStage::MiddleResnetAfterAttention => self
                .mid_block
                .forward_resnet_after_attention(runtime, hidden_states),
            DecodeStage::UpBlock(block_index) => {
                self.up_blocks[block_index].forward(runtime, hidden_states)
            }
            DecodeStage::OutputHead => self.forward_output_head(runtime, hidden_states),
        }
    }
}

fn validate_latent_shape(latents: &MlxArray) -> Result<(), QwenImage21VaeError> {
    let shape = latents.shape();
    if shape.len() == 4
        && shape[3] == tensor_shape::as_i32(LATENT_CHANNEL_COUNT, "latent channels")?
    {
        return Ok(());
    }
    Err(QwenImage21VaeError::invalid_geometry(format!(
        "decoding expects NHWC latents with {LATENT_CHANNEL_COUNT} channels, received {shape:?}"
    )))
}
