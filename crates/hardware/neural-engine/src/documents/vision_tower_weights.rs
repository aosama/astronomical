//! Owned fp16 weight containers for building [`super::vision_tower::VisionTowerWeights`]
//! across packagers and verification tests without duplicating tensor plumbing.

use super::vision_tower::{
    VisionAffineWeights, VisionBlockWeights, VisionLayerNormWeights, VisionTowerShape,
    VisionTowerWeights,
};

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

/// Owned fp16 weights for an entire Qwen3.5 vision tower.
#[derive(Clone, Debug)]
pub struct OwnedVisionTowerWeights {
    pub patch_embed: OwnedVisionAffine,
    pub blocks: Vec<OwnedVisionBlock>,
    pub merger_norm: OwnedVisionLayerNorm,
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
            blocks: borrowed_blocks,
            merger_norm: self.merger_norm.as_borrowed(),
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
        let block = OwnedVisionBlock {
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
                weight_fp16: deterministic_fp16(
                    shape.hidden_channels * shape.hidden_channels,
                    6,
                    0.2,
                ),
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
            blocks: vec![block; block_count],
            merger_norm: OwnedVisionLayerNorm {
                weight_fp16: vec![one_fp16; shape.hidden_channels],
                bias_fp16: deterministic_fp16(shape.hidden_channels, 13, 0.05),
            },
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
