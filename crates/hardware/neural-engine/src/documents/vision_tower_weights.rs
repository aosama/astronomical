//! Owned fp16 weight containers for building [`super::vision_tower::VisionTowerWeights`]
//! across packagers and verification tests without duplicating tensor plumbing.

use super::vision_tower::{
    VisionAffineWeights, VisionBlockWeights, VisionLayerNormWeights, VisionTowerError,
    VisionTowerShape, VisionTowerVariant, VisionTowerWeights,
};

const ANE_CHANNEL_ALIGNMENT: usize = 64;

/// Algebraically zero-pads each ViT block's MLP `intermediate_channels` up to
/// the next multiple of `64` (for example Qwen4's `4,304 -> 4,352 = 68 * 64`).
///
/// Because every block applies `GELU` (`GELU(0) == 0`) between `mlp_fc1` and
/// `mlp_fc2`, appending zero output rows to `mlp_fc1` (weight and bias) and
/// zero input columns to `mlp_fc2` is mathematically exact while eliminating
/// Apple Neural Engine compiler retries on unaligned channel widths.
pub fn align_intermediate_channels_to_multiple_of_64(
    shape: VisionTowerShape,
    weights: &OwnedVisionTowerWeights,
) -> Result<(VisionTowerShape, OwnedVisionTowerWeights), VisionTowerError> {
    if shape.intermediate_channels == 0 || shape.hidden_channels == 0 {
        return Err(VisionTowerError::InvalidShape {
            reason: "vision tower intermediate_channels and hidden_channels must be positive",
        });
    }
    let aligned_intermediate =
        shape.intermediate_channels.div_ceil(ANE_CHANNEL_ALIGNMENT) * ANE_CHANNEL_ALIGNMENT;
    if aligned_intermediate == shape.intermediate_channels {
        return Ok((shape, weights.clone()));
    }
    let mut aligned_blocks = Vec::with_capacity(weights.blocks.len());
    for block in &weights.blocks {
        let padded_fc1 = pad_affine_output_rows(
            &block.mlp_fc1,
            shape.intermediate_channels,
            aligned_intermediate,
            shape.hidden_channels,
        )?;
        let padded_fc2 = pad_affine_input_columns(
            &block.mlp_fc2,
            shape.hidden_channels,
            shape.intermediate_channels,
            aligned_intermediate,
        )?;
        aligned_blocks.push(OwnedVisionBlock {
            norm1: block.norm1.clone(),
            qkv: block.qkv.clone(),
            attn_proj: block.attn_proj.clone(),
            norm2: block.norm2.clone(),
            mlp_fc1: padded_fc1,
            mlp_fc2: padded_fc2,
        });
    }
    let aligned_shape = VisionTowerShape {
        intermediate_channels: aligned_intermediate,
        ..shape
    };
    let aligned_weights = OwnedVisionTowerWeights {
        patch_embed: weights.patch_embed.clone(),
        class_token_fp16: weights.class_token_fp16.clone(),
        pre_norm: weights.pre_norm.clone(),
        blocks: aligned_blocks,
        merger_norm: weights.merger_norm.clone(),
        merger_fc1: weights.merger_fc1.clone(),
        merger_fc2: weights.merger_fc2.clone(),
    };
    Ok((aligned_shape, aligned_weights))
}

fn pad_affine_output_rows(
    affine: &OwnedVisionAffine,
    source_outputs: usize,
    padded_outputs: usize,
    input_channels: usize,
) -> Result<OwnedVisionAffine, VisionTowerError> {
    let expected_weight = source_outputs * input_channels;
    if affine.weight_fp16.len() != expected_weight {
        return Err(VisionTowerError::WeightLength {
            tensor_name: "block.mlp.linear_fc1",
            expected: expected_weight,
            actual: affine.weight_fp16.len(),
        });
    }
    if affine.bias_fp16.len() != source_outputs {
        return Err(VisionTowerError::WeightLength {
            tensor_name: "block.mlp.linear_fc1",
            expected: source_outputs,
            actual: affine.bias_fp16.len(),
        });
    }
    let mut weight_fp16 = vec![0_u16; padded_outputs * input_channels];
    weight_fp16[..expected_weight].copy_from_slice(&affine.weight_fp16);
    let mut bias_fp16 = vec![0_u16; padded_outputs];
    bias_fp16[..source_outputs].copy_from_slice(&affine.bias_fp16);
    Ok(OwnedVisionAffine {
        weight_fp16,
        bias_fp16,
    })
}

fn pad_affine_input_columns(
    affine: &OwnedVisionAffine,
    output_channels: usize,
    source_inputs: usize,
    padded_inputs: usize,
) -> Result<OwnedVisionAffine, VisionTowerError> {
    let expected_weight = output_channels * source_inputs;
    if affine.weight_fp16.len() != expected_weight {
        return Err(VisionTowerError::WeightLength {
            tensor_name: "block.mlp.linear_fc2",
            expected: expected_weight,
            actual: affine.weight_fp16.len(),
        });
    }
    let mut weight_fp16 = vec![0_u16; output_channels * padded_inputs];
    for row_index in 0..output_channels {
        let src_start = row_index * source_inputs;
        let dst_start = row_index * padded_inputs;
        weight_fp16[dst_start..dst_start + source_inputs]
            .copy_from_slice(&affine.weight_fp16[src_start..src_start + source_inputs]);
    }
    Ok(OwnedVisionAffine {
        weight_fp16,
        bias_fp16: affine.bias_fp16.clone(),
    })
}

/// Owned fp16 weight and bias vectors for a single linear projection.
#[derive(Clone, Debug)]
pub struct OwnedVisionAffine {
    pub weight_fp16: Vec<u16>,
    pub bias_fp16: Vec<u16>,
}

impl OwnedVisionAffine {
    #[must_use]
    pub fn as_borrowed(&self) -> VisionAffineWeights<'_> {
        VisionAffineWeights {
            weight_fp16: &self.weight_fp16,
            bias_fp16: &self.bias_fp16,
        }
    }
}

/// Owned fp16 gain and bias vectors for a LayerNorm.
#[derive(Clone, Debug)]
pub struct OwnedVisionLayerNorm {
    pub weight_fp16: Vec<u16>,
    pub bias_fp16: Vec<u16>,
}

impl OwnedVisionLayerNorm {
    #[must_use]
    pub fn as_borrowed(&self) -> VisionLayerNormWeights<'_> {
        VisionLayerNormWeights {
            weight_fp16: &self.weight_fp16,
            bias_fp16: &self.bias_fp16,
        }
    }
}

/// Owned fp16 weights for one Qwen3.5 vision transformer block.
#[derive(Clone, Debug)]
pub struct OwnedVisionBlock {
    pub norm1: OwnedVisionLayerNorm,
    pub qkv: OwnedVisionAffine,
    pub attn_proj: OwnedVisionAffine,
    pub norm2: OwnedVisionLayerNorm,
    pub mlp_fc1: OwnedVisionAffine,
    pub mlp_fc2: OwnedVisionAffine,
}

impl OwnedVisionBlock {
    #[must_use]
    pub fn as_borrowed(&self) -> VisionBlockWeights<'_> {
        VisionBlockWeights {
            norm1: self.norm1.as_borrowed(),
            qkv: self.qkv.as_borrowed(),
            attn_proj: self.attn_proj.as_borrowed(),
            norm2: self.norm2.as_borrowed(),
            mlp_fc1: self.mlp_fc1.as_borrowed(),
            mlp_fc2: self.mlp_fc2.as_borrowed(),
        }
    }
}

/// Owned fp16 weights for an entire Vision Transformer tower.
#[derive(Clone, Debug)]
pub struct OwnedVisionTowerWeights {
    pub patch_embed: OwnedVisionAffine,
    pub class_token_fp16: Option<Vec<u16>>,
    pub pre_norm: Option<OwnedVisionLayerNorm>,
    pub blocks: Vec<OwnedVisionBlock>,
    pub merger_norm: Option<OwnedVisionLayerNorm>,
    pub merger_fc1: OwnedVisionAffine,
    pub merger_fc2: OwnedVisionAffine,
}

impl OwnedVisionTowerWeights {
    #[must_use]
    pub fn as_borrowed(&self) -> VisionTowerWeights<'_> {
        let mut borrowed_blocks = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            borrowed_blocks.push(block.as_borrowed());
        }
        VisionTowerWeights {
            patch_embed: self.patch_embed.as_borrowed(),
            class_token_fp16: self.class_token_fp16.as_deref(),
            pre_norm: self
                .pre_norm
                .as_ref()
                .map(OwnedVisionLayerNorm::as_borrowed),
            blocks: borrowed_blocks,
            merger_norm: self
                .merger_norm
                .as_ref()
                .map(OwnedVisionLayerNorm::as_borrowed),
            merger_fc1: self.merger_fc1.as_borrowed(),
            merger_fc2: self.merger_fc2.as_borrowed(),
        }
    }

    /// Generates deterministic synthetic fp16 weights matching `shape` for unit
    /// and Core ML contract tests.
    #[must_use]
    pub fn synthetic(shape: VisionTowerShape, block_count: usize) -> Self {
        let merger_in = shape.merger_input_channels();
        let one_fp16 = 0x3c00_u16;
        let block = synthetic_vision_block(shape, one_fp16);
        let (class_token_fp16, pre_norm, merger_norm) = match shape.variant {
            VisionTowerVariant::Qwen3_5 => (
                None,
                None,
                Some(OwnedVisionLayerNorm {
                    weight_fp16: vec![one_fp16; shape.hidden_channels],
                    bias_fp16: deterministic_fp16(shape.hidden_channels, 13, 0.05),
                }),
            ),
            VisionTowerVariant::Inkling2 => (
                Some(deterministic_fp16(shape.hidden_channels, 18, 0.1)),
                Some(OwnedVisionLayerNorm {
                    weight_fp16: vec![one_fp16; shape.hidden_channels],
                    bias_fp16: deterministic_fp16(shape.hidden_channels, 19, 0.05),
                }),
                None,
            ),
        };
        Self {
            patch_embed: OwnedVisionAffine {
                weight_fp16: deterministic_fp16(
                    shape.hidden_channels * shape.patch_input_channels,
                    1,
                    0.4,
                ),
                bias_fp16: deterministic_fp16(shape.hidden_channels, 2, 0.1),
            },
            class_token_fp16,
            pre_norm,
            blocks: vec![block; block_count],
            merger_norm,
            merger_fc1: OwnedVisionAffine {
                weight_fp16: deterministic_fp16(merger_in * merger_in, 14, 0.15),
                bias_fp16: deterministic_fp16(merger_in, 15, 0.05),
            },
            merger_fc2: OwnedVisionAffine {
                weight_fp16: deterministic_fp16(shape.output_channels * merger_in, 16, 0.15),
                bias_fp16: deterministic_fp16(shape.output_channels, 17, 0.05),
            },
        }
    }
}

fn synthetic_vision_block(shape: VisionTowerShape, one_fp16: u16) -> OwnedVisionBlock {
    OwnedVisionBlock {
        norm1: OwnedVisionLayerNorm {
            weight_fp16: vec![one_fp16; shape.hidden_channels],
            bias_fp16: deterministic_fp16(shape.hidden_channels, 3, 0.05),
        },
        qkv: OwnedVisionAffine {
            weight_fp16: deterministic_fp16(
                shape.hidden_channels * 3 * shape.hidden_channels,
                4,
                0.2,
            ),
            bias_fp16: deterministic_fp16(shape.hidden_channels * 3, 5, 0.05),
        },
        attn_proj: OwnedVisionAffine {
            weight_fp16: deterministic_fp16(shape.hidden_channels * shape.hidden_channels, 6, 0.2),
            bias_fp16: deterministic_fp16(shape.hidden_channels, 7, 0.05),
        },
        norm2: OwnedVisionLayerNorm {
            weight_fp16: vec![one_fp16; shape.hidden_channels],
            bias_fp16: deterministic_fp16(shape.hidden_channels, 8, 0.05),
        },
        mlp_fc1: OwnedVisionAffine {
            weight_fp16: deterministic_fp16(
                shape.intermediate_channels * shape.hidden_channels,
                9,
                0.2,
            ),
            bias_fp16: deterministic_fp16(shape.intermediate_channels, 10, 0.05),
        },
        mlp_fc2: OwnedVisionAffine {
            weight_fp16: deterministic_fp16(
                shape.hidden_channels * shape.intermediate_channels,
                11,
                0.2,
            ),
            bias_fp16: deterministic_fp16(shape.hidden_channels, 12, 0.05),
        },
    }
}

fn deterministic_fp16(length: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut state = seed;
    let mut output = Vec::with_capacity(length);
    for _ in 0..length {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let centered = ((state >> 33) as f32 / (u32::MAX as f32)) - 0.5;
        output.push(crate::weights::half_precision::f32_to_f16_bits(
            centered * scale,
        ));
    }
    output
}
