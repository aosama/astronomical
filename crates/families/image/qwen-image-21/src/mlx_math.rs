//! Shared MLX arithmetic primitives for the Qwen-Image-2.1 family.
//!
//! The denoising transformer and the text encoder share two things: the artifact's 4-bit affine
//! quantization and the diffusers FP32 normalization and rotary boundaries. Both therefore live
//! here once instead of per module. Precision rules follow the references exactly: activations
//! travel in their model dtype (BF16) while every normalization and the rotary rotation compute
//! in FP32 and cast back.
//!
//! One deliberate duplication: the family's pure CPU references (`qwen_image_21::norm` for the
//! zero-centered RMSNorm, `qwen_image_21::rope` for the frequency tables, `qwen_image_21::time`
//! for the timestep sinusoid) reimplement the same formulas in f64 so unit tests can check the
//! runtime path without a GPU. Keep the pairs in step when either side changes: the runtime side
//! is the one the artifact sees, the CPU side is the oracle.

use runtime_integration::{MlxRuntime, MlxSafetensors};

use super::QwenImage21EngineError;
use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::affine_quantized_linear::{
    AffineQuantizedLinear, AffineQuantizedLinearError,
};
use model_primitives::fp32_layers::rotate_adjacent_pairs;
pub(crate) use model_primitives::fp32_layers::{fp32_layer_norm, fp32_rms_norm};

/// One 4-bit affine-quantized projection of the reviewed artifact, bound from
/// its safetensors and applied through the shared quantized linear.
#[derive(Debug)]
pub(crate) struct QuantizedLinear(AffineQuantizedLinear);

impl QuantizedLinear {
    pub(crate) fn load(
        tensors: &MlxSafetensors,
        prefix: &str,
        input_width: usize,
        output_width: usize,
    ) -> Result<Self, QwenImage21EngineError> {
        let packed_tensors = [
            tensors.tensor(&format!("{prefix}.weight"))?,
            tensors.tensor(&format!("{prefix}.scales"))?,
            tensors.tensor(&format!("{prefix}.biases"))?,
        ];
        Ok(Self(AffineQuantizedLinear::bind(
            prefix,
            packed_tensors,
            input_width,
            output_width,
        )?))
    }

    /// Validates sibling projections sharing `input_width` and concatenates them
    /// along output axis 0 into one fused `AffineQuantizedLinear` (#3536).
    pub(crate) fn load_concatenated(
        runtime: &MlxRuntime,
        tensors: &MlxSafetensors,
        prefixes: &[&str],
        fused_prefix: &str,
        input_width: usize,
        each_output_width: usize,
    ) -> Result<Self, QwenImage21EngineError> {
        let parts = prefixes
            .iter()
            .map(|prefix| Self::load(tensors, prefix, input_width, each_output_width))
            .collect::<Result<Vec<_>, _>>()?;
        let array_triples: Vec<Vec<&MlxArray>> = parts.iter().map(|part| part.0.arrays()).collect();
        let weights: Vec<&MlxArray> = array_triples.iter().map(|triple| triple[0]).collect();
        let scales: Vec<&MlxArray> = array_triples.iter().map(|triple| triple[1]).collect();
        let biases: Vec<&MlxArray> = array_triples.iter().map(|triple| triple[2]).collect();
        let fused_weight = runtime.concatenate_axis(&weights, 0)?;
        let fused_scales = runtime.concatenate_axis(&scales, 0)?;
        let fused_biases = runtime.concatenate_axis(&biases, 0)?;
        runtime.evaluate_arrays(&[&fused_weight, &fused_scales, &fused_biases])?;
        Ok(Self(AffineQuantizedLinear::bind(
            fused_prefix,
            [fused_weight, fused_scales, fused_biases],
            input_width,
            each_output_width * prefixes.len(),
        )?))
    }

    pub(crate) fn forward(
        &self,
        runtime: &MlxRuntime,
        activations: &MlxArray,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        Ok(self.0.forward(runtime, activations)?)
    }

    pub(crate) fn gather_dequantized_rows(
        &self,
        runtime: &MlxRuntime,
        row_ids: &MlxArray,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        Ok(self.0.gather_dequantized_rows(runtime, row_ids)?)
    }
}

impl From<AffineQuantizedLinearError> for QwenImage21EngineError {
    fn from(quantized_linear_error: AffineQuantizedLinearError) -> Self {
        match quantized_linear_error {
            AffineQuantizedLinearError::TensorShape {
                tensor_name,
                actual_shape,
                expected_shape,
            } => Self::WeightShape {
                tensor_name,
                actual_shape,
                expected_shape,
            },
            AffineQuantizedLinearError::InputWidth {
                expected_width,
                actual_shape,
            } => Self::InvalidInput {
                description: format!(
                    "projection expected trailing width {expected_width}, received {actual_shape:?}"
                ),
            },
            AffineQuantizedLinearError::Mlx(runtime_error) => Self::Mlx(runtime_error),
        }
    }
}

/// Validates a loaded tensor's shape against the expected dimensions.
pub(crate) fn validate_shape(
    prefix: &str,
    tensor_role: &str,
    tensor: &MlxArray,
    expected_shape: &[usize],
) -> Result<(), QwenImage21EngineError> {
    let expected_i32 = expected_shape
        .iter()
        .map(|dimension| {
            i32::try_from(*dimension).map_err(|_| QwenImage21EngineError::InvalidInput {
                description: "tensor dimension exceeds the MLX integer range".to_owned(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if tensor.shape() != expected_i32 {
        return Err(QwenImage21EngineError::WeightShape {
            tensor_name: format!("{prefix}.{tensor_role}"),
            actual_shape: tensor.shape(),
            expected_shape: expected_shape.to_vec(),
        });
    }
    Ok(())
}

/// Zero-centered RMSNorm: FP32 chain `x * rrms * (weight + 1)`, then cast.
///
/// The runtime counterpart of `qwen_image_21::norm::zero_center_rms_norm`, which computes the same
/// formula on the CPU in f64 for comparison by unit tests.
pub(crate) fn fp32_zero_center_rms_norm(
    runtime: &MlxRuntime,
    input: &MlxArray,
    weight: &MlxArray,
    epsilon: f32,
) -> Result<MlxArray, QwenImage21EngineError> {
    let input_f32 = runtime.astype(input, MlxDtype::Float32)?;
    let normalized_f32 = runtime.rms_norm_without_weight(&input_f32, epsilon)?;
    let weight_f32 = runtime.astype(weight, MlxDtype::Float32)?;
    let unit = runtime.full(&[], 1.0, MlxDtype::Float32)?;
    let scale = runtime.add(&weight_f32, &unit)?;
    let scaled = runtime.multiply(&normalized_f32, &scale)?;
    Ok(runtime.astype(&scaled, input.dtype())?)
}

/// Applies the rotary rotation to `(B, S, H, D)` heads with adjacent real/imaginary pairs.
///
/// The reference uses the complex form (`view_as_complex` on `reshape(..., -1, 2)` multiplied by
/// the polar frequencies), which in real arithmetic is `x·cos + rotate(x)·sin` where `rotate`
/// swaps each adjacent pair to `(-imag, +real)`. The cosine/sine tables arrive as
/// `[S, D]` — every frequency repeated across its pair — and broadcast over batch and heads.
pub(crate) fn apply_rope(
    runtime: &MlxRuntime,
    input: &MlxArray,
    cosines: &MlxArray,
    sines: &MlxArray,
) -> Result<MlxArray, QwenImage21EngineError> {
    let shape = input.shape();
    if shape.len() != 4 {
        return Err(QwenImage21EngineError::InvalidInput {
            description: "rotary rotation expects 4D query/key heads".to_owned(),
        });
    }
    if cosines.shape() != [shape[1], shape[3]] || sines.shape() != cosines.shape() {
        return Err(QwenImage21EngineError::InvalidInput {
            description: "rotary tables must match the token and channel counts".to_owned(),
        });
    }
    Ok(rotate_adjacent_pairs(runtime, input, cosines, sines)?)
}

/// Attention scale `1 / sqrt(head_dim)`, matching the reference SDPA default.
pub(crate) fn attention_scale(head_width: usize) -> Result<f32, QwenImage21EngineError> {
    let width =
        f32::from(
            u16::try_from(head_width).map_err(|_| QwenImage21EngineError::InvalidInput {
                description: "attention head width exceeds exact f32 range".to_owned(),
            })?,
        );
    Ok(width.sqrt().recip())
}

/// Fused scaled dot-product attention over `(B, H, S, D)` heads — the unmasked path where
/// every key is visible.
pub(crate) fn fused_attention(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
) -> Result<MlxArray, QwenImage21EngineError> {
    Ok(runtime.scaled_dot_product_attention(queries, keys, values, scale)?)
}
