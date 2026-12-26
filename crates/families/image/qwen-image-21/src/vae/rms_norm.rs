//! The VAE's L2 RMS normalization expressed over channel-last MLX activations,
//! backed by fused FP32-accumulated Metal kernels (`vae_l2_norm` with optional
//! fused `SiLU`, issue #3536).

use std::rc::Rc;

use image_generation::mlx_vae_primitives::{VaeActivationNorm, validate_nhwc_channels};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21VaeError;
use super::fused_vae_kernels::QwenImage21VaeKernels;
use super::tensor_shape;

const NORMALIZE_L2_FLOOR: f32 = 0.000_000_000_001;

#[derive(Debug)]
pub(super) struct QwenImage21VaeRmsNorm {
    channels: usize,
    scale: f32,
    gamma_float32: MlxArray,
    params_float32: MlxArray,
    kernels: Rc<QwenImage21VaeKernels>,
}

impl QwenImage21VaeRmsNorm {
    pub(super) fn load(
        runtime: &MlxRuntime,
        tensors: &MlxSafetensors,
        kernels: Rc<QwenImage21VaeKernels>,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, QwenImage21VaeError> {
        let gamma = tensors.tensor(&format!("{prefix}.gamma"))?;
        tensor_shape::validate_shape(prefix, "gamma", &gamma, &[channels])?;
        let scale = (channels as f64).sqrt() as f32;
        let gamma_float32 = runtime.astype(&gamma, MlxDtype::Float32)?;
        let params_float32 = runtime.array_from_f32(&[NORMALIZE_L2_FLOOR, scale], &[2])?;
        runtime.evaluate_arrays(&[&gamma_float32, &params_float32])?;
        Ok(Self {
            channels,
            scale,
            gamma_float32,
            params_float32,
            kernels,
        })
    }

    fn apply(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        apply_silu: bool,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        if self.kernels.is_metal_available() {
            return self.kernels.l2_norm(
                runtime,
                input,
                &self.gamma_float32,
                &self.params_float32,
                self.channels,
                apply_silu,
            );
        }
        let _shape = validate_nhwc_channels(input, self.channels, "RMS norm")?;
        composed_l2_norm_fallback(runtime, input, &self.gamma_float32, self.scale, apply_silu)
    }
}

impl VaeActivationNorm<QwenImage21VaeError> for QwenImage21VaeRmsNorm {
    fn forward(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        self.apply(runtime, input, false)
    }

    fn forward_with_silu(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, QwenImage21VaeError> {
        self.apply(runtime, input, true)
    }
}

pub(super) fn composed_l2_norm_fallback(
    runtime: &MlxRuntime,
    input: &MlxArray,
    gamma_float32: &MlxArray,
    scale: f32,
    apply_silu: bool,
) -> Result<MlxArray, QwenImage21VaeError> {
    let input_f32 = runtime.astype(input, MlxDtype::Float32)?;
    let squared = runtime.multiply(&input_f32, &input_f32)?;
    let summed_squares = runtime.sum_axis(&squared, 3, true)?;
    let floored_norm = runtime.clip(
        &runtime.sqrt(&summed_squares)?,
        NORMALIZE_L2_FLOOR,
        f32::MAX,
    )?;
    let normalized = runtime.divide(&input_f32, &floored_norm)?;
    let scaled = runtime.multiply_scalar(&normalized, scale)?;
    let weighted = runtime.multiply(&scaled, gamma_float32)?;
    let activated = if apply_silu {
        runtime.silu(&weighted)?
    } else {
        weighted
    };
    Ok(runtime.astype(&activated, input.dtype())?)
}
