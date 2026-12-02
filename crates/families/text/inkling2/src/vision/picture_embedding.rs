//! A picture's sub-patch pixels to the tower's first rows: each sub-patch
//! projected, its resampled learned position added, and the class row put
//! in front.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::picture_geometry::PictureGeometry;
use super::tower_parts::require_shape;
use crate::network::{TensorScope, WeightArrays};
use crate::pack::VisionDescription;

pub(crate) struct PictureEmbedding {
    /// `[sub_patch_values, hidden]`, transposed once at load.
    transposed_patch_projection: MlxArray,
    /// `[position_grid_size², hidden]`.
    position_table: MlxArray,
    class_embedding: MlxArray,
    class_position_embedding: MlxArray,
}

impl PictureEmbedding {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        vision: &VisionDescription,
    ) -> Result<Self, MlxRuntimeError> {
        let patch_projection = tensors.required("patch_embedding.weight")?;
        require_shape(
            &patch_projection,
            &[vision.hidden_size, vision.sub_patch_value_count()],
            "the patch projection",
        )?;
        let position_table = tensors.required("position_embedding.weight")?;
        let table_rows = vision.position_grid_size * vision.position_grid_size;
        require_shape(
            &position_table,
            &[table_rows, vision.hidden_size],
            "the position table",
        )?;
        let class_embedding = tensors.required("class_embedding")?;
        let class_position_embedding = tensors.required("cls_position_embedding")?;
        require_shape(
            &class_embedding,
            &[vision.hidden_size],
            "the class embedding",
        )?;
        require_shape(
            &class_position_embedding,
            &[vision.hidden_size],
            "the class position",
        )?;
        Ok(Self {
            transposed_patch_projection: tensors
                .runtime()
                .transpose_axes(&patch_projection, &[1, 0])?,
            position_table,
            class_embedding,
            class_position_embedding,
        })
    }

    /// `[1 + sub_patches, hidden]` from `[sub_patches, sub_patch_values]`
    /// already in the tower's type.
    pub(crate) fn embed(
        &self,
        runtime: &MlxRuntime,
        sub_patch_rows: &MlxArray,
        geometry: &PictureGeometry,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let projected = runtime.matmul(sub_patch_rows, &self.transposed_patch_projection)?;
        let positioned = runtime.add(
            &projected,
            &self.blended_positions(runtime, &projected, geometry)?,
        )?;
        let class_row = runtime.astype(
            &runtime.add(&self.class_embedding, &self.class_position_embedding)?,
            positioned.dtype(),
        )?;
        Ok(runtime.concatenate_axis(&[&runtime.expand_dims(&class_row, 0)?, &positioned], 0)?)
    }

    /// The four table rows of every sub-patch, blended in float32 and
    /// narrowed to the rows' type.
    fn blended_positions(
        &self,
        runtime: &MlxRuntime,
        projected: &MlxArray,
        geometry: &PictureGeometry,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let projected_shape = projected.shape();
        let sampled = runtime.take_axis(&self.position_table, &geometry.position_table_rows, 0)?;
        let corners = runtime.reshape(&sampled, &[projected_shape[0], 4, projected_shape[1]])?;
        let weighted = runtime.multiply(
            &runtime.astype(&corners, MlxDtype::Float32)?,
            &geometry.position_weights,
        )?;
        Ok(runtime.astype(&runtime.sum_axis(&weighted, 1, false)?, projected.dtype())?)
    }

    /// The type the tower's activations travel in: its weights' own.
    pub(crate) fn tower_dtype(&self) -> MlxDtype {
        self.transposed_patch_projection.dtype()
    }
}

impl WeightArrays for PictureEmbedding {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.transposed_patch_projection);
        arrays.push(&self.position_table);
        arrays.push(&self.class_embedding);
        arrays.push(&self.class_position_embedding);
    }
}
