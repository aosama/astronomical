//! Complete native MLX FLUX.2 Klein decoder.

use std::rc::Rc;

use runtime_integration::MlxRuntime;

use crate::tensor_store::{Flux2KleinTensorStore, map_component_weight_files};
use crate::weight_layout::Flux2KleinComponentWeightFiles;

use model_primitives::performance_attribution::{PerformanceAttribution, PerformanceOperation};

use super::convolution;
use super::fused_vae_kernels::Flux2KleinVaeKernels;
use super::{
    FLUX2_KLEIN_PACKED_LATENT_CHANNEL_COUNT, FLUX2_KLEIN_VAE_LATENT_CHANNEL_COUNT,
    Flux2KleinChannelLastConv2d, Flux2KleinGroupNorm, Flux2KleinPackedLatentLayout,
    Flux2KleinVaeDecodeAdvance, Flux2KleinVaeError, Flux2KleinVaeMiddleAttention,
    Flux2KleinVaeResnetBlock, Flux2KleinVaeTilingConfig, Flux2KleinVaeUpBlock,
};
use mlx_bridge::MlxArray;

const DECODER_CHANNELS: [usize; 4] = [512, 512, 256, 128];
pub(super) const OUTPUT_CHANNELS: usize = 3;
pub(super) const BATCH_NORM_EPSILON: f32 = 0.000_1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Flux2KleinVaeDecodeMode {
    Complete,
    /// Retained only as a acceptance seam; production rejects independent tiles.
    Tiled(Flux2KleinVaeTilingConfig),
}

#[derive(Debug)]
pub struct Flux2KleinVaeDecoder {
    pub(super) running_mean: MlxArray,
    pub(super) running_variance: MlxArray,
    pub(super) post_quant_conv: Flux2KleinChannelLastConv2d,
    pub(super) conv_in: Flux2KleinChannelLastConv2d,
    pub(super) middle_resnet_before_attention: Flux2KleinVaeResnetBlock,
    pub(super) middle_attention: Flux2KleinVaeMiddleAttention,
    pub(super) middle_resnet_after_attention: Flux2KleinVaeResnetBlock,
    pub(super) up_blocks: [Flux2KleinVaeUpBlock; 4],
    pub(super) output_norm: Flux2KleinGroupNorm,
    pub(super) conv_out: Flux2KleinChannelLastConv2d,
}

fn load_up_blocks(
    runtime: &MlxRuntime,
    vae_store: &Flux2KleinTensorStore,
    kernels: &Rc<Flux2KleinVaeKernels>,
) -> Result<[Flux2KleinVaeUpBlock; 4], Flux2KleinVaeError> {
    let specs = [
        (0, 512, 512, true),
        (1, 512, 512, true),
        (2, 512, 256, true),
        (3, 256, 128, false),
    ];
    let mut blocks = Vec::with_capacity(specs.len());
    for (block_index, input_channels, output_channels, has_upsample) in specs {
        blocks.push(Flux2KleinVaeUpBlock::load(
            runtime,
            vae_store,
            Rc::clone(kernels),
            block_index,
            input_channels,
            output_channels,
            has_upsample,
        )?);
    }
    blocks
        .try_into()
        .map_err(|_| Flux2KleinVaeError::latent_geometry("expected exactly 4 VAE up blocks"))
}

impl Flux2KleinVaeDecoder {
    pub fn load(
        runtime: &MlxRuntime,
        vae_weight_files: Flux2KleinComponentWeightFiles,
    ) -> Result<Self, Flux2KleinVaeError> {
        let mut attribution = PerformanceAttribution::disabled();
        Self::load_with_performance_attribution(runtime, vae_weight_files, &mut attribution)
    }

    pub fn load_with_performance_attribution(
        runtime: &MlxRuntime,
        vae_weight_files: Flux2KleinComponentWeightFiles,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Self, Flux2KleinVaeError> {
        let file_read_metrics = performance_attribution.positional_file_read_metrics();
        let vae_store = performance_attribution
            .measure_operation(PerformanceOperation::ImageVaeComponentMapping, |_| {
                map_component_weight_files(&vae_weight_files, runtime, file_read_metrics.as_ref())
            })?;
        performance_attribution
            .measure_operation(PerformanceOperation::ImageVaeComponentLoading, |_| {
                Self::bind(runtime, &vae_store)
            })
    }

    fn bind(
        runtime: &MlxRuntime,
        vae_store: &Flux2KleinTensorStore,
    ) -> Result<Self, Flux2KleinVaeError> {
        let running_mean = vae_store.dense(runtime, "bn.running_mean")?;
        let running_variance = vae_store.dense(runtime, "bn.running_var")?;
        convolution::validate_shape(
            "bn",
            "running_mean",
            &running_mean,
            &[FLUX2_KLEIN_PACKED_LATENT_CHANNEL_COUNT],
        )?;
        convolution::validate_shape(
            "bn",
            "running_var",
            &running_variance,
            &[FLUX2_KLEIN_PACKED_LATENT_CHANNEL_COUNT],
        )?;
        let kernels = Rc::new(Flux2KleinVaeKernels::declare()?);
        let middle_prefix = "decoder.mid_block";
        Ok(Self {
            running_mean,
            running_variance,
            post_quant_conv: Flux2KleinChannelLastConv2d::load(
                runtime,
                vae_store,
                "post_quant_conv",
                FLUX2_KLEIN_VAE_LATENT_CHANNEL_COUNT,
                FLUX2_KLEIN_VAE_LATENT_CHANNEL_COUNT,
                1,
                0,
            )?,
            conv_in: Flux2KleinChannelLastConv2d::load(
                runtime,
                vae_store,
                "decoder.conv_in",
                FLUX2_KLEIN_VAE_LATENT_CHANNEL_COUNT,
                DECODER_CHANNELS[0],
                3,
                1,
            )?,
            middle_resnet_before_attention: Flux2KleinVaeResnetBlock::load(
                runtime,
                vae_store,
                Rc::clone(&kernels),
                &format!("{middle_prefix}.resnets.0"),
                DECODER_CHANNELS[0],
                DECODER_CHANNELS[0],
            )?,
            middle_attention: Flux2KleinVaeMiddleAttention::load(
                runtime,
                vae_store,
                Rc::clone(&kernels),
                &format!("{middle_prefix}.attentions.0"),
                DECODER_CHANNELS[0],
            )?,
            middle_resnet_after_attention: Flux2KleinVaeResnetBlock::load(
                runtime,
                vae_store,
                Rc::clone(&kernels),
                &format!("{middle_prefix}.resnets.1"),
                DECODER_CHANNELS[0],
                DECODER_CHANNELS[0],
            )?,
            up_blocks: load_up_blocks(runtime, vae_store, &kernels)?,
            output_norm: Flux2KleinGroupNorm::load(
                runtime,
                vae_store,
                kernels,
                "decoder.conv_norm_out",
                DECODER_CHANNELS[3],
            )?,
            conv_out: Flux2KleinChannelLastConv2d::load(
                runtime,
                vae_store,
                "decoder.conv_out",
                DECODER_CHANNELS[3],
                OUTPUT_CHANNELS,
                3,
                1,
            )?,
        })
    }

    pub fn decode_packed_latents(
        &self,
        runtime: &MlxRuntime,
        packed_latents: &MlxArray,
        layout: Flux2KleinPackedLatentLayout,
        mode: Flux2KleinVaeDecodeMode,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        let mut attribution = PerformanceAttribution::disabled();
        self.decode_packed_latents_with_performance_attribution(
            runtime,
            packed_latents,
            layout,
            mode,
            &mut attribution,
        )
    }

    pub fn decode_packed_latents_with_performance_attribution(
        &self,
        runtime: &MlxRuntime,
        packed_latents: &MlxArray,
        layout: Flux2KleinPackedLatentLayout,
        mode: Flux2KleinVaeDecodeMode,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, Flux2KleinVaeError> {
        let mut state = self.start_decode_packed_latents_with_performance_attribution(
            runtime,
            packed_latents,
            layout,
            mode,
            performance_attribution,
        )?;
        loop {
            match self.advance_decode_with_performance_attribution(
                runtime,
                state,
                performance_attribution,
            )? {
                Flux2KleinVaeDecodeAdvance::Decoding(next_state) => state = next_state,
                Flux2KleinVaeDecodeAdvance::PixelsReady(decoded_pixels) => {
                    return Ok(decoded_pixels);
                }
            }
        }
    }
}
