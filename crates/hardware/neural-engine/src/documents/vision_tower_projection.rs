//! Linear 1×1 convolution stages for the pure-ANE Vision Transformer tower
//! (issue #3660): dense FP16 or CoreML8 `DynW8` (`W8A8` per-channel signed INT8
//! weights with dynamic per-patch activation rescaling) and automatic
//! contraction splitting at `2,048` input channels.
//!
//! Delegates the bias-free projection math to [`super::w8a8_linear_projection`]
//! so vision and text prefill ANE offload share one verified CoreML8 implementation.

use super::lut4_quantization::DEFAULT_LUT_ROWS_PER_TABLE;
use super::mil_graph::{GraphValue, MilGraph};
use super::mil_graph_operations::BinaryOperation;
use super::vision_tower::{VisionAffineWeights, VisionTowerError};
use super::vision_tower_attention::VisionAttentionTiling;
#[cfg(test)]
pub(crate) use super::w8a8_linear_projection::equal_contraction_part_count;
use super::w8a8_linear_projection::{
    DEFAULT_CONTRACTION_PART_WIDTH, LinearProjectionEncoding, LinearProjectionError,
    LinearWeightSource, append_linear_projection,
};

/// Deepest `1x1 conv` contraction that runs at Apple Neural Engine's full
/// systolic rate (`~18.6 TFLOP/s` FP16 / `25–31 TOPS` INT8 vs `~9.6 TFLOP/s`
/// unsplit at `4,096`).
pub const DEFAULT_VISION_CONTRACTION_PART_WIDTH: usize = DEFAULT_CONTRACTION_PART_WIDTH;

/// Architectural role of a Vision Transformer linear stage so mixed-precision
/// encodings can keep attention/merger lossless while compressing MLP blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionProjectionRole {
    PatchEmbed,
    Attention,
    Mlp,
    Merger,
}

/// Weight and activation encoding for Vision Transformer linear projections on ANE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionProjectionEncoding {
    /// Dense FP16 weight blobs and FP16 activations (`0.83 GB` for 27-block Qwen4 ViT).
    /// Lossless baseline and required for M1 (`A13`), where `int8` folds back to fp16.
    #[default]
    DenseFp16,
    /// CoreML8 `W8A8` (`constexpr_affine_dequantize` per-channel signed `int8`
    /// weights with dynamic per-patch activation rescaling into `[-1, 1]`, `0.42 GB`
    /// for 27-block Qwen4 ViT). Activates ANE's `25–31 TOPS` INT8 systolic path
    /// on M2+ (`A14+`) without calibration.
    DynamicW8A8,
    /// Mixed precision (#3690): keeps patch embed, attention QKV/Out, and 2x2
    /// merger in `DenseFp16`, while running the heavy ViT MLP (`fc1`/`fc2`) in
    /// `DynamicW8A8`.
    Fp16AttentionDynamicW8A8Mlp,
    /// Output-channel-grouped 4-bit Lloyd-Max LUT palettization (`~215 MiB` for
    /// 27-block Qwen4 ViT — below `SMALL_VISION_SIDECAR_THRESHOLD_BYTES` so all
    /// 5 buckets stay cached in `aned`, universal M1–M6, #3690).
    Lut4 { rows_per_table: usize },
    /// Mixed precision (#3690): keeps patch embed, attention QKV/Out, and 2x2
    /// merger in `DenseFp16`, while compressing the ViT MLP (`fc1`/`fc2`) to
    /// 4-bit output-grouped Lloyd-Max LUTs.
    Fp16AttentionLut4Mlp { rows_per_table: usize },
}

impl VisionProjectionEncoding {
    /// Default 4-bit LUT encoding using `DEFAULT_LUT_ROWS_PER_TABLE` (`32`).
    #[must_use]
    pub const fn lut4_default() -> Self {
        Self::Lut4 {
            rows_per_table: DEFAULT_LUT_ROWS_PER_TABLE,
        }
    }

    /// Default mixed FP16-attention + 4-bit-LUT-MLP encoding.
    #[must_use]
    pub const fn fp16_attention_lut4_mlp_default() -> Self {
        Self::Fp16AttentionLut4Mlp {
            rows_per_table: DEFAULT_LUT_ROWS_PER_TABLE,
        }
    }

    /// Resolves the underlying linear stage encoding for `role`.
    #[must_use]
    pub const fn for_role(self, role: VisionProjectionRole) -> LinearProjectionEncoding {
        match (self, role) {
            (Self::DenseFp16, _) => LinearProjectionEncoding::DenseFp16,
            (Self::DynamicW8A8, _) => LinearProjectionEncoding::DynamicW8A8,
            (Self::Fp16AttentionDynamicW8A8Mlp, VisionProjectionRole::Mlp) => {
                LinearProjectionEncoding::DynamicW8A8
            }
            (Self::Fp16AttentionDynamicW8A8Mlp, _) => LinearProjectionEncoding::DenseFp16,
            (Self::Lut4 { rows_per_table }, _) => {
                LinearProjectionEncoding::Lut4OutputGroup { rows_per_table }
            }
            (Self::Fp16AttentionLut4Mlp { rows_per_table }, VisionProjectionRole::Mlp) => {
                LinearProjectionEncoding::Lut4OutputGroup { rows_per_table }
            }
            (Self::Fp16AttentionLut4Mlp { .. }, _) => LinearProjectionEncoding::DenseFp16,
        }
    }
}

impl From<VisionProjectionEncoding> for LinearProjectionEncoding {
    fn from(encoding: VisionProjectionEncoding) -> Self {
        encoding.for_role(VisionProjectionRole::Mlp)
    }
}

/// Complete compilation options for building a Vision Transformer multifunction MIL package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionTowerBuildOptions {
    pub attention_tiling: VisionAttentionTiling,
    pub projection_encoding: VisionProjectionEncoding,
    pub contraction_part_width: usize,
}

impl Default for VisionTowerBuildOptions {
    fn default() -> Self {
        Self {
            attention_tiling: VisionAttentionTiling::default(),
            projection_encoding: VisionProjectionEncoding::DenseFp16,
            contraction_part_width: DEFAULT_VISION_CONTRACTION_PART_WIDTH,
        }
    }
}

impl VisionTowerBuildOptions {
    pub(crate) fn validate(self) -> Result<(), VisionTowerError> {
        self.attention_tiling.validate()?;
        if self.contraction_part_width == 0 {
            return Err(VisionTowerError::InvalidShape {
                reason: "vision contraction_part_width must be positive",
            });
        }
        Ok(())
    }
}

/// Emits one `[1, input_channels, 1, P] -> [1, output_channels, 1, P]` linear
/// projection plus fp16 bias using `encoding`, splitting contractions wider
/// than `contraction_part_width` into equal channel-axis parts accumulated in fp16.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_vision_affine_projection(
    graph: &mut MilGraph,
    input: &GraphValue,
    weights: VisionAffineWeights<'_>,
    output_channels: usize,
    input_channels: usize,
    encoding: VisionProjectionEncoding,
    role: VisionProjectionRole,
    contraction_part_width: usize,
) -> Result<GraphValue, VisionTowerError> {
    let projected = append_linear_projection(
        graph,
        input,
        LinearWeightSource::Fp16(weights.weight_fp16),
        output_channels,
        input_channels,
        encoding.for_role(role),
        contraction_part_width,
    )
    .map_err(map_linear_projection_error)?;
    let bias = graph.fp16_weight_blob(&[1, output_channels, 1, 1], weights.bias_fp16)?;
    Ok(graph.binary(BinaryOperation::Add, &projected, &bias)?)
}

fn map_linear_projection_error(error: LinearProjectionError) -> VisionTowerError {
    match error {
        LinearProjectionError::MilGraph(graph_error) => VisionTowerError::Graph(graph_error),
        LinearProjectionError::InvalidShape { reason } => VisionTowerError::InvalidShape { reason },
        LinearProjectionError::WeightLengthMismatch { .. } => VisionTowerError::InvalidShape {
            reason: "vision projection weight length does not match declared channels",
        },
    }
}

#[cfg(test)]
#[path = "vision_tower_projection_tests.rs"]
mod tests;
