//! The vision tower: one picture's sub-patch pixels to one language-model
//! row per region.
//!
//! Its tensors stay lazy until a picture runs, so assembling the tower
//! reads no weight; serving decides when to open it again and let them go.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::ProcessedImage;

use super::picture_embedding::PictureEmbedding;
use super::picture_geometry::PictureGeometry;
use super::tower_parts::{DenseProjection, LayerNorm, tower_error, wide_gelu};
use super::vision_encoder_layer::VisionEncoderLayer;
use crate::network::{PackTensors, WeightArrays, byte_count_of};
use crate::pack::{PackDescription, VisionDescription};

/// Where the pack keeps the tower's tensors.
const VISION_TOWER_TENSORS: &str = "model.vision_tower";

pub(crate) struct VisionTower {
    vision: VisionDescription,
    embedding: PictureEmbedding,
    pre_norm: LayerNorm,
    layers: Vec<VisionEncoderLayer>,
    merger_in: DenseProjection,
    merger_out: DenseProjection,
}

impl VisionTower {
    /// The pack's tower, or `None` for a text-only pack. Nothing is read
    /// into memory until a picture runs.
    pub(crate) fn load(
        tensors: &PackTensors<'_>,
        description: &PackDescription,
    ) -> Result<Option<Self>, MlxRuntimeError> {
        let Some(vision) = description.vision else {
            return Ok(None);
        };
        let tower = tensors.scope(VISION_TOWER_TENSORS);
        let mut layers = Vec::with_capacity(vision.layer_count as usize);
        for layer_index in 0..vision.layer_count {
            layers.push(VisionEncoderLayer::load(
                &tower.scope(&format!("layers.{layer_index}")),
                &vision,
            )?);
        }
        let merged_width = vision.sub_patches_per_region() * vision.hidden_size;
        let merger = tower.scope("merger");
        Ok(Some(Self {
            embedding: PictureEmbedding::load(&tower.scope("embeddings"), &vision)?,
            pre_norm: LayerNorm::load(
                &tower.scope("pre_layernorm"),
                vision.hidden_size,
                vision.layer_norm_epsilon,
            )?,
            layers,
            merger_in: DenseProjection::load(
                &merger.scope("linear_1"),
                vision.projector_has_bias,
                merged_width,
                vision.projection_hidden_size,
            )?,
            merger_out: DenseProjection::load(
                &merger.scope("linear_2"),
                vision.projector_has_bias,
                vision.projection_hidden_size,
                description.hidden_size,
            )?,
            vision,
        }))
    }

    /// One picture's rows, `[regions, text_hidden]`, still lazy.
    pub(crate) fn picture_rows(
        &self,
        runtime: &MlxRuntime,
        processed_image: &ProcessedImage,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let region_row_count = processed_image.image_grid.height_patch_count as i32;
        let region_column_count = processed_image.image_grid.width_patch_count as i32;
        let geometry =
            PictureGeometry::of(runtime, region_row_count, region_column_count, &self.vision)?;
        let sub_patch_rows = self.uploaded_sub_patches(runtime, processed_image)?;
        let mut rows = self.embedding.embed(runtime, &sub_patch_rows, &geometry)?;
        rows = self.pre_norm.apply(runtime, &rows)?;
        for layer in &self.layers {
            rows = layer.apply(runtime, &rows, &geometry)?;
        }
        self.merged(
            runtime,
            &rows,
            processed_image.image_token_count_after_spatial_merge,
        )
    }

    /// The processor's float32 rows, checked against the tower's tiling and
    /// narrowed to the tower's type.
    fn uploaded_sub_patches(
        &self,
        runtime: &MlxRuntime,
        processed_image: &ProcessedImage,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let expected_rows = processed_image.image_token_count_after_spatial_merge
            * self.vision.sub_patches_per_region() as usize;
        if processed_image.pixel_values_column_count != self.vision.sub_patch_value_count() as usize
            || processed_image.pixel_values_row_count != expected_rows
        {
            return Err(tower_error("the picture was tiled for another tower"));
        }
        let row_count = i32::try_from(expected_rows)
            .map_err(|_| tower_error("the picture has more sub-patches than MLX indexes"))?;
        let uploaded = runtime.array_from_f32(
            &processed_image.pixel_values,
            &[row_count, self.vision.sub_patch_value_count()],
        )?;
        Ok(runtime.astype(&uploaded, self.embedding.tower_dtype())?)
    }

    /// Drops the class row, joins each region's sub-patch rows and projects
    /// them to the language model's width.
    fn merged(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
        region_count: usize,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let shape = rows.shape();
        let patch_rows = runtime.slice(rows, &[1, 0], &shape, &[1, 1])?;
        let region_count = i32::try_from(region_count)
            .map_err(|_| tower_error("the picture has more regions than MLX indexes"))?;
        let joined = runtime.reshape(
            &patch_rows,
            &[
                region_count,
                self.vision.sub_patches_per_region() * self.vision.hidden_size,
            ],
        )?;
        let lifted = self.merger_in.apply(runtime, &joined)?;
        self.merger_out
            .apply(runtime, &wide_gelu(runtime, &lifted)?)
    }

    /// The compact activation dtype emitted by this vision tower.
    pub(crate) fn output_dtype(&self) -> mlx_bridge::MlxDtype {
        self.embedding.tower_dtype()
    }

    /// The bytes of every weight the tower reads.
    pub(crate) fn payload_bytes(&self) -> u64 {
        let mut arrays = Vec::new();
        self.append_weight_arrays(&mut arrays);
        byte_count_of(&arrays)
    }
}

impl WeightArrays for VisionTower {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.embedding.append_weight_arrays(arrays);
        self.pre_norm.append_weight_arrays(arrays);
        for layer in &self.layers {
            layer.append_weight_arrays(arrays);
        }
        self.merger_in.append_weight_arrays(arrays);
        self.merger_out.append_weight_arrays(arrays);
    }
}

#[cfg(test)]
#[path = "vision_tower_reference_tests.rs"]
mod vision_tower_reference_tests;
