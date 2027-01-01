//! Pure Apple Neural Engine MIL document for the Qwen3.5 / Qwen3-VL Vision
//! Transformer tower (patch projection, 24 ViT blocks with 2D RoPE and masked
//! full self-attention, and 2×2 spatial patch merger).
//!
//! All patch-count buckets (`patches_256`, `patches_576`, `patches_1024`, ...)
//! live inside one multifunction `.mlpackage` sharing a single deduplicated
//! dense fp16 `weights/weight.bin`. Every projection and self-attention op
//! stays in channel-major `[1, C, 1, P]` / `[1, H, D, P]` layout so the 24
//! transformer blocks need zero tensor transposes; only the final 2×2 spatial
//! merge performs one reshape-transpose to preserve Qwen3-VL's block-major
//! channel concatenation order.

use thiserror::Error;

use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_operations::{BinaryOperation, GeluMode};
use super::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use super::package_layout::MlProgramPackageContents;
use super::vision_tower_attention::{VisionAttentionTiling, attend_vision_heads};
use super::vision_tower_projection::{
    VisionProjectionRole, VisionTowerBuildOptions, append_vision_affine_projection,
};
use crate::graph_interface::{GraphFeature, GraphInterface, GraphInterfaceError};

pub const VISION_PATCH_INPUTS_NAME: &str = "patch_inputs";
pub const VISION_POSITION_EMBEDDINGS_NAME: &str = "position_embeddings";
pub const VISION_ROTARY_COSINES_NAME: &str = "rotary_cosines";
pub const VISION_ROTARY_SINES_NAME: &str = "rotary_sines";
pub const VISION_ATTENTION_MASK_NAME: &str = "attention_mask";
pub const VISION_EMBEDDINGS_OUTPUT_NAME: &str = "visual_embeddings";

/// Additive attention logit bias applied to padded patch positions so padded
/// keys contribute zero softmax weight while keeping padded queries finite.
pub const VISION_MASKED_ATTENTION_SCORE: f32 = -10_000.0;

/// Canonical multifunction entry point name for a vision patch-count bucket.
#[must_use]
pub fn vision_function_name_for_patches(patch_count: usize) -> String {
    format!("patches_{patch_count}")
}

/// Architecture dimensions of a Qwen3.5 Vision Transformer tower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionTowerShape {
    pub patch_input_channels: usize,
    pub hidden_channels: usize,
    pub head_count: usize,
    pub intermediate_channels: usize,
    pub spatial_merge_size: usize,
    pub output_channels: usize,
    pub layer_norm_epsilon: f32,
}

impl VisionTowerShape {
    /// Builds a validated vision tower shape from explicit channel and block dimensions.
    #[must_use]
    pub const fn new(
        patch_input_channels: usize,
        hidden_channels: usize,
        head_count: usize,
        intermediate_channels: usize,
        spatial_merge_size: usize,
        output_channels: usize,
        layer_norm_epsilon: f32,
    ) -> Self {
        Self {
            patch_input_channels,
            hidden_channels,
            head_count,
            intermediate_channels,
            spatial_merge_size,
            output_channels,
            layer_norm_epsilon,
        }
    }

    /// Channels per self-attention head (`hidden_channels / head_count`).
    #[must_use]
    pub const fn head_dimension(&self) -> usize {
        self.hidden_channels / self.head_count
    }

    /// Number of unmerged patches combined into one output visual token (`spatial_merge_size^2`).
    #[must_use]
    pub const fn spatial_merge_area(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// Input channel width of `merger.linear_fc1` (`hidden_channels * spatial_merge_area`).
    #[must_use]
    pub const fn merger_input_channels(&self) -> usize {
        self.hidden_channels * self.spatial_merge_area()
    }

    fn validate(&self) -> Result<(), VisionTowerError> {
        let required_positive = [
            self.patch_input_channels,
            self.hidden_channels,
            self.head_count,
            self.intermediate_channels,
            self.spatial_merge_size,
            self.output_channels,
        ];
        if required_positive.contains(&0) {
            return Err(VisionTowerError::InvalidShape {
                reason: "vision tower dimensions must all be positive",
            });
        }
        if !self.hidden_channels.is_multiple_of(self.head_count) {
            return Err(VisionTowerError::InvalidShape {
                reason: "hidden_channels must divide evenly by head_count",
            });
        }
        if !self.head_dimension().is_multiple_of(4) {
            return Err(VisionTowerError::InvalidShape {
                reason: "head_dimension must be divisible by 4 for 2D vision RoPE",
            });
        }
        Ok(())
    }
}

/// Dense fp16 linear projection weight `[output_channels, input_channels]` and bias `[output_channels]`.
#[derive(Clone, Copy)]
pub struct VisionAffineWeights<'a> {
    pub weight_fp16: &'a [u16],
    pub bias_fp16: &'a [u16],
}

/// Dense fp16 LayerNorm scale and shift parameters `[channels]`.
#[derive(Clone, Copy)]
pub struct VisionLayerNormWeights<'a> {
    pub weight_fp16: &'a [u16],
    pub bias_fp16: &'a [u16],
}

/// All weights belonging to one Qwen3.5 vision transformer block.
#[derive(Clone, Copy)]
pub struct VisionBlockWeights<'a> {
    pub norm1: VisionLayerNormWeights<'a>,
    pub qkv: VisionAffineWeights<'a>,
    pub attn_proj: VisionAffineWeights<'a>,
    pub norm2: VisionLayerNormWeights<'a>,
    pub mlp_fc1: VisionAffineWeights<'a>,
    pub mlp_fc2: VisionAffineWeights<'a>,
}

/// Complete weight set for compiling a Qwen3.5 vision tower into Core ML MIL.
pub struct VisionTowerWeights<'a> {
    /// Patch projection weight pre-transposed to `[hidden_channels, C, T, H, W]`
    /// so flattened `C,T,H,W` patch vectors project directly via 1×1 convolution.
    pub patch_embed: VisionAffineWeights<'a>,
    pub blocks: Vec<VisionBlockWeights<'a>>,
    pub merger_norm: VisionLayerNormWeights<'a>,
    pub merger_fc1: VisionAffineWeights<'a>,
    pub merger_fc2: VisionAffineWeights<'a>,
}

/// Why a vision tower MIL document or interface could not be constructed.
#[derive(Debug, Error)]
pub enum VisionTowerError {
    #[error(transparent)]
    Graph(#[from] MilGraphError),
    #[error(transparent)]
    Interface(#[from] GraphInterfaceError),
    #[error("invalid vision tower shape: {reason}")]
    InvalidShape { reason: &'static str },
    #[error("patch bucket {patch_count} must be positive and divisible by merge area {merge_area}")]
    InvalidPatchBucket {
        patch_count: usize,
        merge_area: usize,
    },
    #[error("vision tower requires at least one patch bucket")]
    EmptyPatchBuckets,
    #[error("vision tower requires at least one transformer block")]
    EmptyBlockStack,
    #[error("vision tensor {tensor_name} holds {actual} fp16 values, expected {expected}")]
    WeightLength {
        tensor_name: &'static str,
        expected: usize,
        actual: usize,
    },
}

/// Reconstructs the exact [`GraphInterface`] for one compiled patch bucket
/// without rebuilding MIL operations. Used when loading `vision_tower.mlmodelc`.
pub fn vision_tower_function_interface(
    shape: VisionTowerShape,
    patch_count: usize,
) -> Result<GraphInterface, VisionTowerError> {
    shape.validate()?;
    validate_patch_bucket(shape, patch_count)?;
    let merged_token_count = patch_count / shape.spatial_merge_area();
    let inputs = vision_bucket_input_features(shape, patch_count)?;
    let outputs = vec![GraphFeature::new(
        VISION_EMBEDDINGS_OUTPUT_NAME,
        shape.output_channels,
        merged_token_count,
    )?];
    Ok(GraphInterface::new(inputs, outputs)?)
}

fn vision_bucket_input_features(
    shape: VisionTowerShape,
    patch_count: usize,
) -> Result<Vec<GraphFeature>, VisionTowerError> {
    Ok(vec![
        GraphFeature::new(
            VISION_PATCH_INPUTS_NAME,
            shape.patch_input_channels,
            patch_count,
        )?,
        GraphFeature::new(
            VISION_POSITION_EMBEDDINGS_NAME,
            shape.hidden_channels,
            patch_count,
        )?,
        GraphFeature::new(
            VISION_ROTARY_COSINES_NAME,
            shape.head_dimension(),
            patch_count,
        )?,
        GraphFeature::new(
            VISION_ROTARY_SINES_NAME,
            shape.head_dimension(),
            patch_count,
        )?,
        GraphFeature::new(VISION_ATTENTION_MASK_NAME, patch_count, 1)?,
    ])
}

/// Builds a Core ML multifunction `.mlpackage` for the Qwen3.5 / Qwen4 vision
/// tower covering every patch-count bucket in `patch_buckets` with one shared
/// weight blob.
pub fn vision_tower_multifunction_document(
    shape: VisionTowerShape,
    weights: &VisionTowerWeights<'_>,
    patch_buckets: &[usize],
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), VisionTowerError> {
    vision_tower_multifunction_document_with_options(
        shape,
        weights,
        patch_buckets,
        VisionTowerBuildOptions::default(),
    )
}

/// Same as [`vision_tower_multifunction_document`], with explicit control over
/// vision self-attention query tiling (used by A/B hardware benchmarks and
/// exactness contracts).
pub fn vision_tower_multifunction_document_with_tiling(
    shape: VisionTowerShape,
    weights: &VisionTowerWeights<'_>,
    patch_buckets: &[usize],
    attention_tiling: VisionAttentionTiling,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), VisionTowerError> {
    vision_tower_multifunction_document_with_options(
        shape,
        weights,
        patch_buckets,
        VisionTowerBuildOptions {
            attention_tiling,
            ..VisionTowerBuildOptions::default()
        },
    )
}

/// Same as [`vision_tower_multifunction_document`], with full control over
/// attention tiling, projection weight encoding (`DenseFp16` vs `DynamicW8A8`),
/// and contraction splitting width.
pub fn vision_tower_multifunction_document_with_options(
    shape: VisionTowerShape,
    weights: &VisionTowerWeights<'_>,
    patch_buckets: &[usize],
    options: VisionTowerBuildOptions,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), VisionTowerError> {
    shape.validate()?;
    options.validate()?;
    if patch_buckets.is_empty() {
        return Err(VisionTowerError::EmptyPatchBuckets);
    }
    validate_tower_weights(shape, weights)?;

    let mut program = MilMultiFunctionProgram::new();
    for &patch_count in patch_buckets {
        validate_patch_bucket(shape, patch_count)?;
        let function_name = vision_function_name_for_patches(patch_count);
        let graph = build_vision_bucket_graph(
            program.start_function(),
            shape,
            weights,
            patch_count,
            options,
        )?;
        program.commit_function(&function_name, graph)?;
    }
    let default_function = vision_function_name_for_patches(patch_buckets[0]);
    Ok(program.finish(&default_function)?)
}

fn build_vision_bucket_graph(
    mut graph: MilGraph,
    shape: VisionTowerShape,
    weights: &VisionTowerWeights<'_>,
    patch_count: usize,
    options: VisionTowerBuildOptions,
) -> Result<MilGraph, VisionTowerError> {
    let mut input_features = vision_bucket_input_features(shape, patch_count)?.into_iter();
    let patch_inputs = graph.input(input_features.next().expect("patch_inputs"));
    let position_embeddings = graph.input(input_features.next().expect("position_embeddings"));
    let rotary_cosines = graph.input(input_features.next().expect("rotary_cosines"));
    let rotary_sines = graph.input(input_features.next().expect("rotary_sines"));
    let attention_mask_input = graph.input(input_features.next().expect("attention_mask"));

    let rotary_cosines_4d = graph.reshape(
        &rotary_cosines,
        &[1, 1, shape.head_dimension(), patch_count],
    )?;
    let rotary_sines_4d =
        graph.reshape(&rotary_sines, &[1, 1, shape.head_dimension(), patch_count])?;
    let attention_mask_4d = graph.reshape(&attention_mask_input, &[1, 1, 1, patch_count])?;

    let projected_patches = append_vision_affine_projection(
        &mut graph,
        &patch_inputs,
        weights.patch_embed,
        shape.hidden_channels,
        shape.patch_input_channels,
        options.projection_encoding,
        VisionProjectionRole::PatchEmbed,
        options.contraction_part_width,
    )?;
    let mut hidden_states = graph.binary(
        BinaryOperation::Add,
        &projected_patches,
        &position_embeddings,
    )?;

    for block_weights in &weights.blocks {
        hidden_states = append_vision_block(
            &mut graph,
            &hidden_states,
            shape,
            *block_weights,
            patch_count,
            &rotary_cosines_4d,
            &rotary_sines_4d,
            &attention_mask_4d,
            options,
        )?;
    }

    let merged_embeddings = append_patch_merger(
        &mut graph,
        &hidden_states,
        shape,
        weights,
        patch_count,
        options,
    )?;
    graph.output(VISION_EMBEDDINGS_OUTPUT_NAME, &merged_embeddings)?;
    Ok(graph)
}

#[allow(clippy::too_many_arguments)]
fn append_vision_block(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    shape: VisionTowerShape,
    block: VisionBlockWeights<'_>,
    patch_count: usize,
    rotary_cosines_4d: &GraphValue,
    rotary_sines_4d: &GraphValue,
    attention_mask_4d: &GraphValue,
    options: VisionTowerBuildOptions,
) -> Result<GraphValue, VisionTowerError> {
    let norm1_output = affine_layer_norm(
        graph,
        hidden_states,
        block.norm1,
        shape.hidden_channels,
        shape.layer_norm_epsilon,
    )?;
    let attention_output = append_vision_attention(
        graph,
        &norm1_output,
        shape,
        block.qkv,
        block.attn_proj,
        patch_count,
        rotary_cosines_4d,
        rotary_sines_4d,
        attention_mask_4d,
        options,
    )?;
    let post_attention = graph.binary(BinaryOperation::Add, hidden_states, &attention_output)?;

    let norm2_output = affine_layer_norm(
        graph,
        &post_attention,
        block.norm2,
        shape.hidden_channels,
        shape.layer_norm_epsilon,
    )?;
    let mlp_hidden = append_vision_affine_projection(
        graph,
        &norm2_output,
        block.mlp_fc1,
        shape.intermediate_channels,
        shape.hidden_channels,
        options.projection_encoding,
        VisionProjectionRole::Mlp,
        options.contraction_part_width,
    )?;
    let mlp_activated = graph.gelu(&mlp_hidden, GeluMode::TanhApproximation)?;
    let mlp_output = append_vision_affine_projection(
        graph,
        &mlp_activated,
        block.mlp_fc2,
        shape.hidden_channels,
        shape.intermediate_channels,
        options.projection_encoding,
        VisionProjectionRole::Mlp,
        options.contraction_part_width,
    )?;
    Ok(graph.binary(BinaryOperation::Add, &post_attention, &mlp_output)?)
}

#[allow(clippy::too_many_arguments)]
fn append_vision_attention(
    graph: &mut MilGraph,
    normalized_hidden: &GraphValue,
    shape: VisionTowerShape,
    qkv_weights: VisionAffineWeights<'_>,
    proj_weights: VisionAffineWeights<'_>,
    patch_count: usize,
    rotary_cosines_4d: &GraphValue,
    rotary_sines_4d: &GraphValue,
    attention_mask_4d: &GraphValue,
    options: VisionTowerBuildOptions,
) -> Result<GraphValue, VisionTowerError> {
    let head_dimension = shape.head_dimension();
    let qkv_projected = append_vision_affine_projection(
        graph,
        normalized_hidden,
        qkv_weights,
        shape.hidden_channels * 3,
        shape.hidden_channels,
        options.projection_encoding,
        VisionProjectionRole::Attention,
        options.contraction_part_width,
    )?;
    let qkv_parts = graph.split(&qkv_projected, 1, 3)?;
    let heads_shape = [1, shape.head_count, head_dimension, patch_count];
    let queries = graph.reshape(&qkv_parts[0], &heads_shape)?;
    let keys = graph.reshape(&qkv_parts[1], &heads_shape)?;
    let values = graph.reshape(&qkv_parts[2], &heads_shape)?;

    let rotated_queries = apply_vision_rope(graph, &queries, rotary_cosines_4d, rotary_sines_4d)?;
    let rotated_keys = apply_vision_rope(graph, &keys, rotary_cosines_4d, rotary_sines_4d)?;

    // Pre-scaling Q before Q^T @ K matches Qwen3-VL's head_dim^(-0.5) scaling
    // while keeping dot products well inside fp16 range on the Neural Engine.
    let attention_scale = (head_dimension as f64).powf(-0.5) as f32;
    let scaled_queries = graph.scale(&rotated_queries, attention_scale)?;
    let attended_heads = attend_vision_heads(
        graph,
        &scaled_queries,
        &rotated_keys,
        &values,
        attention_mask_4d,
        patch_count,
        options.attention_tiling,
    )?;
    let attended_channels =
        graph.reshape(&attended_heads, &[1, shape.hidden_channels, 1, patch_count])?;
    append_vision_affine_projection(
        graph,
        &attended_channels,
        proj_weights,
        shape.hidden_channels,
        shape.hidden_channels,
        options.projection_encoding,
        VisionProjectionRole::Attention,
        options.contraction_part_width,
    )
}

fn apply_vision_rope(
    graph: &mut MilGraph,
    head_states: &GraphValue,
    rotary_cosines_4d: &GraphValue,
    rotary_sines_4d: &GraphValue,
) -> Result<GraphValue, VisionTowerError> {
    let halves = graph.split(head_states, 2, 2)?;
    let negated_second_half = graph.scale(&halves[1], -1.0)?;
    let rotated_half = graph.concat(&[&negated_second_half, &halves[0]], 2)?;
    let cosine_term = graph.binary(BinaryOperation::Multiply, head_states, rotary_cosines_4d)?;
    let sine_term = graph.binary(BinaryOperation::Multiply, &rotated_half, rotary_sines_4d)?;
    Ok(graph.binary(BinaryOperation::Add, &cosine_term, &sine_term)?)
}

fn append_patch_merger(
    graph: &mut MilGraph,
    hidden_states: &GraphValue,
    shape: VisionTowerShape,
    weights: &VisionTowerWeights<'_>,
    patch_count: usize,
    options: VisionTowerBuildOptions,
) -> Result<GraphValue, VisionTowerError> {
    let normalized = affine_layer_norm(
        graph,
        hidden_states,
        weights.merger_norm,
        shape.hidden_channels,
        shape.layer_norm_epsilon,
    )?;
    let merge_area = shape.spatial_merge_area();
    let merged_token_count = patch_count / merge_area;
    let merger_input_channels = shape.merger_input_channels();

    // Channel-major [1, C, 1, M * A] must reorder intra-block patch index A
    // ahead of C before flattening into [1, A * C, 1, M] so each merged token
    // concatenates [patch_0_channels, patch_1_channels, ...] as in Qwen3-VL.
    let grouped_patches = graph.reshape(
        &normalized,
        &[1, shape.hidden_channels, merged_token_count, merge_area],
    )?;
    let block_first = graph.transpose(&grouped_patches, &[0, 3, 1, 2])?;
    let merged_input = graph.reshape(
        &block_first,
        &[1, merger_input_channels, 1, merged_token_count],
    )?;

    let merger_hidden = append_vision_affine_projection(
        graph,
        &merged_input,
        weights.merger_fc1,
        merger_input_channels,
        merger_input_channels,
        options.projection_encoding,
        VisionProjectionRole::Merger,
        options.contraction_part_width,
    )?;
    let merger_activated = graph.gelu(&merger_hidden, GeluMode::Exact)?;
    append_vision_affine_projection(
        graph,
        &merger_activated,
        weights.merger_fc2,
        shape.output_channels,
        merger_input_channels,
        options.projection_encoding,
        VisionProjectionRole::Merger,
        options.contraction_part_width,
    )
}

fn affine_layer_norm(
    graph: &mut MilGraph,
    input: &GraphValue,
    norm: VisionLayerNormWeights<'_>,
    channel_count: usize,
    epsilon: f32,
) -> Result<GraphValue, VisionTowerError> {
    let normalized = graph.layer_norm(input, &[1], epsilon)?;
    let gain = graph.fp16_weight_blob(&[1, channel_count, 1, 1], norm.weight_fp16)?;
    let shift = graph.fp16_weight_blob(&[1, channel_count, 1, 1], norm.bias_fp16)?;
    let scaled = graph.binary(BinaryOperation::Multiply, &normalized, &gain)?;
    Ok(graph.binary(BinaryOperation::Add, &scaled, &shift)?)
}

fn validate_patch_bucket(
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

fn validate_tower_weights(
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
    for block in &weights.blocks {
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
        )?;
    }
    let merger_in = shape.merger_input_channels();
    check_norm("merger.norm", weights.merger_norm, shape.hidden_channels)?;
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

#[cfg(test)]
#[path = "vision_tower_tests.rs"]
pub(super) mod tests;
