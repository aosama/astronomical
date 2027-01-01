//! Direct Qwen3.5 vision execution for the pinned Qwen3.5 artifact.
//!
//! Source lineage: Rust translation of an upstream open-source Qwen3-VL vision
//! implementation, reused for Qwen3.5 (see third-party/THIRD_PARTY_NOTICES).
//! Keep the operation graph, tensor layouts, dtypes, and addition order aligned
//! with that source: BF16 makes algebraically equivalent rewrites observably
//! different. See third-party/THIRD_PARTY_NOTICES for complete attribution.
//!
//! This module does not implement convolution, normalization, matrix
//! multiplication, trigonometry, or attention kernels. Those operations end at
//! MLX-C entry points in `mlx-c/mlx/c/ops.h` or `mlx-c/mlx/c/fast.h`; this code
//! owns only model-specific graph assembly and image-boundary segmentation.

use runtime_integration::MlxRuntime;
use std::cell::Cell;

use super::vision_attention;
use super::vision_attention::Qwen3_5VisionPaddingZeroCache;
use super::vision_rotary_embedding::Qwen3_5VisionRotaryEmbedding;
use super::{
    ProcessedImage, Qwen3_5VisionConfig, Qwen3_5VisionInputPlan, Qwen3_5VisionWeights,
    QwenVisionSidecarArtifact, TextExecutionError,
};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};

#[cfg(test)]
#[path = "vision_model_tests.rs"]
mod tests;

const LAYER_NORM_EPSILON: f32 = 1e-6;

/// Qwen3.5 vision configuration and its visual weights, which hold memory only
/// between an image request's first use and the release that follows it.
#[derive(Debug)]
pub struct Qwen3_5VisionModel {
    config: Qwen3_5VisionConfig,
    weights: Qwen3_5VisionWeights,
    weights_have_been_used: Cell<bool>,
    vision_padding_zero_cache: Qwen3_5VisionPaddingZeroCache,
}

impl Qwen3_5VisionModel {
    #[must_use]
    pub fn resident_payload_bytes(&self) -> u64 {
        if self.weights_have_been_used.get() {
            self.weights.total_payload_bytes()
        } else {
            0
        }
    }
    /// Loads vision weights from indexed separate visual files.
    /// Returns None when visual weights are embedded or absent.
    pub fn load_from_sidecar(
        runtime: &MlxRuntime,
        validated_artifact: &mut impl QwenVisionSidecarArtifact,
    ) -> Result<Option<Self>, TextExecutionError> {
        let config = validated_artifact.vision_config().cloned().ok_or(
            TextExecutionError::InvalidInput {
                description: "validated visual sidecar has no vision configuration",
            },
        )?;
        let Some(weights) = Qwen3_5VisionWeights::load_from_sidecar(runtime, validated_artifact)?
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            config,
            weights,
            weights_have_been_used: Cell::new(false),
            vision_padding_zero_cache: Qwen3_5VisionPaddingZeroCache::new(),
        }))
    }

    /// Loads vision weights embedded in the model shard files, read through
    /// `model_shard_files` in model-shard order.
    pub fn load_from_model_shard_files(
        runtime: &runtime_integration::MlxRuntime,
        vision_config: &Qwen3_5VisionConfig,
        qwen3_5_config: &crate::configuration::Qwen3_5Config,
        model_shard_files: Vec<std::fs::File>,
        vision_tensor_name_to_shard_location: std::collections::HashMap<
            String,
            super::VisionTensorLocation,
        >,
    ) -> Result<Self, TextExecutionError> {
        let weights = Qwen3_5VisionWeights::load_from_model_shard_files(
            runtime,
            vision_config,
            qwen3_5_config,
            model_shard_files,
            vision_tensor_name_to_shard_location,
        )?;
        Ok(Self {
            config: vision_config.clone(),
            weights,
            weights_have_been_used: Cell::new(false),
            vision_padding_zero_cache: Qwen3_5VisionPaddingZeroCache::new(),
        })
    }

    /// The tower's complete payload, whether or not it is in memory right now.
    #[must_use]
    pub const fn tower_payload_bytes(&self) -> u64 {
        self.weights.total_payload_bytes()
    }

    /// Releases the tower's evaluated weights once an image request no longer
    /// needs them, so text requests carry none of the tower's memory.
    ///
    /// Visual embeddings are evaluated and saved to the `astro_ssd_prompt_cache` before this runs, and the
    /// next image request reads the weights from the SSD again. Returns
    /// whether anything was released.
    pub fn release_used_weights(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<bool, TextExecutionError> {
        if !self.weights_have_been_used.get() {
            return Ok(false);
        }
        self.weights.rebind_lazily(runtime)?;
        self.weights_have_been_used.set(false);
        Ok(true)
    }

    /// Projects preprocessed images into text-model-width visual embeddings.
    ///
    /// Shape flow for the pinned model:
    /// `[patches, 1536] -> [patches, 1152] -> 27 transformer blocks ->
    /// [merged_patches, 2048]`. Four neighboring `1152`-wide patch rows become
    /// one merger row because `spatial_merge_size == 2`.
    pub fn forward(
        &self,
        runtime: &MlxRuntime,
        compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
        processed_images: &[ProcessedImage],
    ) -> Result<MlxArray, TextExecutionError> {
        let image_grids = processed_images
            .iter()
            .map(|processed_image| processed_image.image_grid)
            .collect::<Vec<_>>();
        let vision_input_plan = Qwen3_5VisionInputPlan::new(&image_grids, &self.config).map_err(
            |_vision_input_plan_error| TextExecutionError::InvalidInput {
                description: "processed image grids are invalid for Qwen3.5 vision execution",
            },
        )?;
        let pixel_values =
            self.upload_pixel_values(runtime, processed_images, &vision_input_plan)?;
        // Patch rows already arrive in spatial-merge block order. Every later
        // reshape depends on preserving that order; sorting patches into ordinary
        // row-major image order would silently combine unrelated patches.
        let mut hidden_states =
            self.patch_embed(runtime, &pixel_values, vision_input_plan.patch_count())?;
        let interpolated_position_embeddings =
            self.interpolate_position_embeddings(runtime, &vision_input_plan)?;
        hidden_states = runtime.add(&hidden_states, &interpolated_position_embeddings)?;
        let (rotary_cosines, rotary_sines) =
            Qwen3_5VisionRotaryEmbedding::build(runtime, &vision_input_plan, &self.config)?;

        for vision_block_index in 0..self.config.depth() {
            hidden_states = self.forward_vision_block(
                runtime,
                compiled_elementwise_graphs,
                &hidden_states,
                vision_block_index,
                vision_input_plan.attention_sequence_boundaries(),
                &rotary_cosines,
                &rotary_sines,
            )?;
        }
        let visual_embeddings = self.merge_patches(
            runtime,
            &hidden_states,
            vision_input_plan.merged_patch_count(),
        )?;
        self.weights_have_been_used.set(true);
        stored_visual_embedding_rows(runtime, visual_embeddings)
    }
    fn upload_pixel_values(
        &self,
        runtime: &MlxRuntime,
        processed_images: &[ProcessedImage],
        vision_input_plan: &Qwen3_5VisionInputPlan,
    ) -> Result<MlxArray, TextExecutionError> {
        let pixel_values_column_count = self.pixel_values_column_count()?;
        let mut image_pixel_value_arrays = Vec::with_capacity(processed_images.len());
        for processed_image in processed_images {
            if processed_image.pixel_values_column_count != pixel_values_column_count
                || processed_image.pixel_values.len()
                    != processed_image.pixel_values_row_count * pixel_values_column_count
            {
                return Err(TextExecutionError::InvalidInput {
                    description: "processed image pixel values have an invalid shape",
                });
            }
            image_pixel_value_arrays.push(runtime.array_from_f32(
                &processed_image.pixel_values,
                &[
                    usize_to_i32(processed_image.pixel_values_row_count)?,
                    usize_to_i32(pixel_values_column_count)?,
                ],
            )?);
        }
        let uploaded_patch_count = image_pixel_value_arrays
            .iter()
            .try_fold(0_usize, |uploaded_patch_count, pixel_value_array| {
                uploaded_patch_count.checked_add(pixel_value_array.shape()[0] as usize)
            })
            .ok_or(TextExecutionError::InvalidInput {
                description: "processed image patch count overflowed",
            })?;
        if uploaded_patch_count != vision_input_plan.patch_count() {
            return Err(TextExecutionError::InvalidInput {
                description: "processed image pixel rows do not match the image grids",
            });
        }
        let image_pixel_value_references = image_pixel_value_arrays.iter().collect::<Vec<_>>();
        Ok(runtime.concatenate_axis(&image_pixel_value_references, 0)?)
    }
    fn patch_embed(
        &self,
        runtime: &MlxRuntime,
        pixel_values: &MlxArray,
        patch_count: usize,
    ) -> Result<MlxArray, TextExecutionError> {
        let patch_count = usize_to_i32(patch_count)?;
        let in_channels = u32_to_i32(self.config.in_channels())?;
        let temporal_patch_size = u32_to_i32(self.config.temporal_patch_size())?;
        let patch_size = u32_to_i32(self.config.patch_size())?;
        let hidden_size = u32_to_i32(self.config.hidden_size())?;
        let patch_weight = self
            .weights
            .tensor("vision_tower.patch_embed.proj.weight")?;
        let typed_pixel_values = runtime.astype(pixel_values, patch_weight.dtype())?;
        // CPU preprocessing flattens each patch as C,T,H,W. MLX Conv3d requires
        // NDHWC input and ODHWI weights, hence this reshape followed by moving C
        // to the final axis. See MLX `conv3d` docs and `mlx-c/mlx/c/ops.h::mlx_conv3d`.
        let channels_first_patches = runtime.reshape(
            &typed_pixel_values,
            &[
                patch_count,
                in_channels,
                temporal_patch_size,
                patch_size,
                patch_size,
            ],
        )?;
        let channels_last_patches =
            runtime.transpose_axes(&channels_first_patches, &[0, 2, 3, 4, 1])?;
        // Kernel and stride equal the complete patch volume. Therefore every
        // input patch produces exactly one output cell; this Conv3d is the
        // checkpoint's learned patch projection, not a sliding image convolution.
        let projected_patches = runtime.conv3d(
            &channels_last_patches,
            patch_weight,
            [temporal_patch_size, patch_size, patch_size],
            [0, 0, 0],
            [1, 1, 1],
            1,
        )?;
        let patch_bias = self.weights.tensor("vision_tower.patch_embed.proj.bias")?;
        let biased_projected_patches = runtime.add(&projected_patches, patch_bias)?;
        Ok(runtime.reshape(&biased_projected_patches, &[patch_count, hidden_size])?)
    }
    fn interpolate_position_embeddings(
        &self,
        runtime: &MlxRuntime,
        vision_input_plan: &Qwen3_5VisionInputPlan,
    ) -> Result<MlxArray, TextExecutionError> {
        let position_embedding_weight = self.weights.tensor("vision_tower.pos_embed.weight")?;
        let patch_count = usize_to_i32(vision_input_plan.patch_count())?;
        // The learned position table is square, while runtime images are usually
        // rectangular. The CPU plan supplies four table indices and bilinear
        // weights per patch, equivalent to the translated Qwen3-VL interpolation
        // path. `take_axis` reaches `mlx_take_axis`; multiplication
        // and addition reach `mlx_multiply` and `mlx_add` in MLX-C.
        let mut weighted_corner_embeddings = Vec::with_capacity(4);
        for corner_index in 0..4 {
            let corner_indices = runtime.array_from_u32(
                &vision_input_plan.bilinear_corner_indices()[corner_index],
                &[patch_count],
            )?;
            let corner_embeddings =
                runtime.take_axis(position_embedding_weight, &corner_indices, 0)?;
            let corner_weights_f32 = runtime.array_from_f32(
                &vision_input_plan.bilinear_corner_weights()[corner_index],
                &[patch_count, 1],
            )?;
            let corner_weights =
                runtime.astype(&corner_weights_f32, position_embedding_weight.dtype())?;
            weighted_corner_embeddings.push(runtime.multiply(&corner_embeddings, &corner_weights)?);
        }
        // Deliberately preserve upstream left-associative evaluation:
        // `((corner0 + corner1) + corner2) + corner3`. Pairwise reduction changes
        // BF16 rounding and broke one-step parity even though the real-number
        // expression is identical.
        let first_two_corner_interpolation = runtime.add(
            &weighted_corner_embeddings[0],
            &weighted_corner_embeddings[1],
        )?;
        let first_three_corner_interpolation = runtime.add(
            &first_two_corner_interpolation,
            &weighted_corner_embeddings[2],
        )?;
        Ok(runtime.add(
            &first_three_corner_interpolation,
            &weighted_corner_embeddings[3],
        )?)
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_vision_block(
        &self,
        runtime: &MlxRuntime,
        compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
        hidden_states: &MlxArray,
        vision_block_index: u32,
        attention_sequence_boundaries: &[u32],
        rotary_cosines: &MlxArray,
        rotary_sines: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        let vision_block_prefix = format!("vision_tower.blocks.{vision_block_index}");
        let norm1_output =
            self.layer_norm(runtime, hidden_states, &vision_block_prefix, "norm1")?;
        let attention_output = vision_attention::qwen3_5_vision_self_attention(
            runtime,
            compiled_elementwise_graphs,
            &self.config,
            &self.weights,
            &norm1_output,
            &vision_block_prefix,
            attention_sequence_boundaries,
            rotary_cosines,
            rotary_sines,
            &self.vision_padding_zero_cache,
        )?;
        // Pre-normalization transformer block:
        // x = x + Attention(LayerNorm(x)); x = x + MLP(LayerNorm(x)).
        let post_attention_hidden_states = runtime.add(hidden_states, &attention_output)?;
        let norm2_output = self.layer_norm(
            runtime,
            &post_attention_hidden_states,
            &vision_block_prefix,
            "norm2",
        )?;
        let first_mlp_projection = self.linear(
            runtime,
            &norm2_output,
            &format!("{vision_block_prefix}.mlp.linear_fc1"),
        )?;
        // Vision blocks use PyTorch's tanh GELU approximation, unlike the final
        // patch merger which uses exact erf-based GELU. This distinction is part
        // of the Qwen3-VL checkpoint contract and affects output parity.
        let activated_mlp_projection = runtime.gelu_tanh(&first_mlp_projection)?;
        let second_mlp_projection = self.linear(
            runtime,
            &activated_mlp_projection,
            &format!("{vision_block_prefix}.mlp.linear_fc2"),
        )?;
        Ok(runtime.add(&post_attention_hidden_states, &second_mlp_projection)?)
    }
    fn layer_norm(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        vision_block_prefix: &str,
        normalization_name: &str,
    ) -> Result<MlxArray, TextExecutionError> {
        let normalization_prefix = format!("{vision_block_prefix}.{normalization_name}");
        let normalization_weight = self
            .weights
            .tensor(&format!("{normalization_prefix}.weight"))?;
        let normalization_bias = self
            .weights
            .tensor(&format!("{normalization_prefix}.bias"))?;
        Ok(runtime.layer_norm(
            hidden_states,
            normalization_weight,
            normalization_bias,
            LAYER_NORM_EPSILON,
        )?)
    }
    fn merge_patches(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        merged_patch_count: usize,
    ) -> Result<MlxArray, TextExecutionError> {
        let merger_normalization_weight = self.weights.tensor("vision_tower.merger.norm.weight")?;
        let merger_normalization_bias = self.weights.tensor("vision_tower.merger.norm.bias")?;
        let normalized_hidden_states = runtime.layer_norm(
            hidden_states,
            merger_normalization_weight,
            merger_normalization_bias,
            LAYER_NORM_EPSILON,
        )?;
        // Patch rows were laid out as [merged row, merged column, intra row,
        // intra column]. A reshape can therefore concatenate each 2x2 block into
        // one 4*hidden_size vector without a gather or transpose.
        let spatial_merge_area = self.config.spatial_merge_size().pow(2);
        let merger_input_dimension = self
            .config
            .hidden_size()
            .checked_mul(spatial_merge_area)
            .ok_or(TextExecutionError::InvalidInput {
                description: "vision merger input dimension overflowed",
            })?;
        let merged_hidden_states = runtime.reshape(
            &normalized_hidden_states,
            &[
                usize_to_i32(merged_patch_count)?,
                u32_to_i32(merger_input_dimension)?,
            ],
        )?;
        let first_merger_projection = self.linear(
            runtime,
            &merged_hidden_states,
            "vision_tower.merger.linear_fc1",
        )?;
        // The Qwen3-VL patch merger uses exact GELU, not the transformer's tanh
        // approximation.
        let activated_merger_projection = runtime.gelu(&first_merger_projection)?;
        self.linear(
            runtime,
            &activated_merger_projection,
            "vision_tower.merger.linear_fc2",
        )
    }

    fn linear(
        &self,
        runtime: &MlxRuntime,
        input_states: &MlxArray,
        linear_prefix: &str,
    ) -> Result<MlxArray, TextExecutionError> {
        self.weights.linear(runtime, input_states, linear_prefix)
    }

    fn pixel_values_column_count(&self) -> Result<usize, TextExecutionError> {
        [
            self.config.in_channels(),
            self.config.temporal_patch_size(),
            self.config.patch_size(),
            self.config.patch_size(),
        ]
        .into_iter()
        .try_fold(1_usize, |element_count, dimension| {
            element_count.checked_mul(dimension as usize)
        })
        .ok_or(TextExecutionError::InvalidInput {
            description: "vision patch element count overflowed",
        })
    }
}

pub(super) fn usize_to_i32(dimension_size: usize) -> Result<i32, TextExecutionError> {
    i32::try_from(dimension_size).map_err(|_conversion_error| TextExecutionError::InvalidInput {
        description: "vision dimension exceeds the MLX integer range",
    })
}

pub(super) fn u32_to_i32(dimension_size: u32) -> Result<i32, TextExecutionError> {
    i32::try_from(dimension_size).map_err(|_conversion_error| TextExecutionError::InvalidInput {
        description: "vision dimension exceeds the MLX integer range",
    })
}

/// The tower's rows in BF16, the dtype the text model and the
/// `astro_ssd_prompt_cache` take visual embeddings in. A float16 tower (a
/// folded ternary pack keeps its tower in float16) rounds its rows to BF16
/// here, the precision a BF16 tower computes them in throughout; every other
/// tower's rows pass unchanged.
fn stored_visual_embedding_rows(
    runtime: &MlxRuntime,
    visual_embeddings: MlxArray,
) -> Result<MlxArray, TextExecutionError> {
    if visual_embeddings.dtype() != mlx_bridge::MlxDtype::Float16 {
        return Ok(visual_embeddings);
    }
    Ok(runtime.astype(&visual_embeddings, mlx_bridge::MlxDtype::BFloat16)?)
}
