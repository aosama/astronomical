//! Shape, patch-bucket, and weight-buffer validation for pure-ANE Vision
//! Transformer MIL documents.

use super::vision_tower::{
    VisionAffineWeights, VisionBlockWeights, VisionLayerNormWeights, VisionTowerError,
    VisionTowerShape, VisionTowerVariant, VisionTowerWeights,
};

pub(super) fn validate_patch_bucket(
    shape: VisionTowerShape,
    patch_count: usize,
) -> Result<(), VisionTowerError> {
    let merge_area = shape.spatial_merge_area();
    if patch_count == 0 || !patch_count.is_multiple_of(merge_area) {
        return Err(VisionTowerError::InvalidPatchBucket {
            patch_count,
            merge_area,
        });
    }
    Ok(())
}

pub(super) fn validate_tower_weights(
    shape: VisionTowerShape,
    weights: &VisionTowerWeights<'_>,
) -> Result<(), VisionTowerError> {
    if weights.blocks.is_empty() {
        return Err(VisionTowerError::EmptyBlockStack);
    }
    check_affine(
        "patch_embed",
        weights.patch_embed,
        shape.hidden_channels,
        shape.patch_input_channels,
    )?;
    validate_inkling_class_token(shape, weights.class_token_fp16)?;
    if let Some(pre_norm) = weights.pre_norm {
        check_norm("pre_layernorm", pre_norm, shape.hidden_channels)?;
    }
    for block in &weights.blocks {
        validate_block_weights(shape, *block)?;
    }
    let merger_in = shape.merger_input_channels();
    if let Some(merger_norm) = weights.merger_norm {
        check_norm("merger.norm", merger_norm, shape.hidden_channels)?;
    }
    check_affine(
        "merger.linear_fc1",
        weights.merger_fc1,
        merger_in,
        merger_in,
    )?;
    check_affine(
        "merger.linear_fc2",
        weights.merger_fc2,
        shape.output_channels,
        merger_in,
    )
}

fn validate_inkling_class_token(
    shape: VisionTowerShape,
    class_token_fp16: Option<&[u16]>,
) -> Result<(), VisionTowerError> {
    if shape.variant != VisionTowerVariant::Inkling2 {
        return Ok(());
    }
    let Some(class_token) = class_token_fp16 else {
        return Err(VisionTowerError::InvalidShape {
            reason: "Inkling2 vision tower requires class_token_fp16",
        });
    };
    if class_token.len() != shape.hidden_channels {
        return Err(VisionTowerError::WeightLength {
            tensor_name: "embeddings.class_token",
            expected: shape.hidden_channels,
            actual: class_token.len(),
        });
    }
    Ok(())
}

fn validate_block_weights(
    shape: VisionTowerShape,
    block: VisionBlockWeights<'_>,
) -> Result<(), VisionTowerError> {
    check_norm("block.norm1", block.norm1, shape.hidden_channels)?;
    check_affine(
        "block.attn.qkv",
        block.qkv,
        shape.hidden_channels * 3,
        shape.hidden_channels,
    )?;
    check_affine(
        "block.attn.proj",
        block.attn_proj,
        shape.hidden_channels,
        shape.hidden_channels,
    )?;
    check_norm("block.norm2", block.norm2, shape.hidden_channels)?;
    check_affine(
        "block.mlp.linear_fc1",
        block.mlp_fc1,
        shape.intermediate_channels,
        shape.hidden_channels,
    )?;
    check_affine(
        "block.mlp.linear_fc2",
        block.mlp_fc2,
        shape.hidden_channels,
        shape.intermediate_channels,
    )
}

fn check_affine(
    tensor_name: &'static str,
    weights: VisionAffineWeights<'_>,
    output_channels: usize,
    input_channels: usize,
) -> Result<(), VisionTowerError> {
    let expected_weight = output_channels * input_channels;
    if weights.weight_fp16.len() != expected_weight {
        return Err(VisionTowerError::WeightLength {
            tensor_name,
            expected: expected_weight,
            actual: weights.weight_fp16.len(),
        });
    }
    if weights.bias_fp16.len() != output_channels {
        return Err(VisionTowerError::WeightLength {
            tensor_name,
            expected: output_channels,
            actual: weights.bias_fp16.len(),
        });
    }
    Ok(())
}

fn check_norm(
    tensor_name: &'static str,
    norm: VisionLayerNormWeights<'_>,
    channels: usize,
) -> Result<(), VisionTowerError> {
    if norm.weight_fp16.len() != channels {
        return Err(VisionTowerError::WeightLength {
            tensor_name,
            expected: channels,
            actual: norm.weight_fp16.len(),
        });
    }
    if norm.bias_fp16.len() != channels {
        return Err(VisionTowerError::WeightLength {
            tensor_name,
            expected: channels,
            actual: norm.bias_fp16.len(),
        });
    }
    Ok(())
}
