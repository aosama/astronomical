//! One block of the vision tower: attention over the picture's rows, then a
//! two-layer MLP, each from a layer norm and added back scaled by a learned
//! factor per channel.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::picture_geometry::PictureGeometry;
use super::tower_parts::{DenseProjection, LayerNorm, require_shape, wide_gelu};
use crate::network::{TensorScope, WeightArrays, narrowed, widened};
use crate::pack::VisionDescription;

pub(crate) struct VisionEncoderLayer {
    norm_before_attention: LayerNorm,
    query: DenseProjection,
    key: DenseProjection,
    value: DenseProjection,
    attention_output: DenseProjection,
    attention_scale: MlxArray,
    norm_before_mlp: LayerNorm,
    mlp_up: DenseProjection,
    mlp_down: DenseProjection,
    mlp_scale: MlxArray,
    head_count: i32,
    head_dimension: i32,
}

impl VisionEncoderLayer {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        vision: &VisionDescription,
    ) -> Result<Self, MlxRuntimeError> {
        let width = vision.hidden_size;
        let epsilon = vision.layer_norm_epsilon;
        let attention = tensors.scope("self_attn");
        let attention_scale = tensors.required("lambda_1")?;
        let mlp_scale = tensors.required("lambda_2")?;
        require_shape(&attention_scale, &[width], "an attention scale")?;
        require_shape(&mlp_scale, &[width], "an MLP scale")?;
        Ok(Self {
            norm_before_attention: LayerNorm::load(
                &tensors.scope("layernorm_before"),
                width,
                epsilon,
            )?,
            query: DenseProjection::load(&attention.scope("q_proj"), true, width, width)?,
            key: DenseProjection::load(&attention.scope("k_proj"), true, width, width)?,
            value: DenseProjection::load(&attention.scope("v_proj"), true, width, width)?,
            attention_output: DenseProjection::load(
                &attention.scope("out_proj"),
                true,
                width,
                width,
            )?,
            attention_scale,
            norm_before_mlp: LayerNorm::load(&tensors.scope("layernorm_after"), width, epsilon)?,
            mlp_up: DenseProjection::load(
                &tensors.scope("mlp.fc1"),
                true,
                width,
                vision.mlp_hidden_size,
            )?,
            mlp_down: DenseProjection::load(
                &tensors.scope("mlp.fc2"),
                true,
                vision.mlp_hidden_size,
                width,
            )?,
            mlp_scale,
            head_count: vision.head_count,
            head_dimension: vision.head_dimension(),
        })
    }

    /// `[tokens, hidden]` in, the same shape out.
    pub(crate) fn apply(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
        geometry: &PictureGeometry,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let attended = self.attention(
            runtime,
            &self.norm_before_attention.apply(runtime, rows)?,
            geometry,
        )?;
        let rows = runtime.add(rows, &runtime.multiply(&self.attention_scale, &attended)?)?;
        let lifted = self
            .mlp_up
            .apply(runtime, &self.norm_before_mlp.apply(runtime, &rows)?)?;
        let mlp_output = self
            .mlp_down
            .apply(runtime, &wide_gelu(runtime, &lifted)?)?;
        Ok(runtime.add(&rows, &runtime.multiply(&self.mlp_scale, &mlp_output)?)?)
    }

    /// Every token attends to every other token of the picture, class row
    /// included; queries and keys are turned by the picture's positions.
    fn attention(
        &self,
        runtime: &MlxRuntime,
        normed_rows: &MlxArray,
        geometry: &PictureGeometry,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = normed_rows.shape()[0];
        let queries = self.per_head(runtime, &self.query, normed_rows)?;
        let keys = self.per_head(runtime, &self.key, normed_rows)?;
        let values = self.per_head(runtime, &self.value, normed_rows)?;
        // The reference's scale, `head_dim ** -0.5`, in double precision
        // and then narrowed, as Python hands it to MLX.
        let scale = (f64::from(self.head_dimension)).powf(-0.5) as f32;
        let attended = runtime.scaled_dot_product_attention(
            &head_major(runtime, &turned(runtime, &queries, geometry)?)?,
            &head_major(runtime, &turned(runtime, &keys, geometry)?)?,
            &head_major(runtime, &values)?,
            scale,
        )?;
        let per_head = runtime.reshape(
            &attended,
            &[self.head_count, token_count, self.head_dimension],
        )?;
        let token_major = runtime.transpose_axes(&per_head, &[1, 0, 2])?;
        let joined = runtime.reshape(
            &token_major,
            &[token_count, self.head_count * self.head_dimension],
        )?;
        self.attention_output.apply(runtime, &joined)
    }
}

impl VisionEncoderLayer {
    /// One projection of the rows, split into heads: `[tokens, heads,
    /// dimension]`.
    fn per_head(
        &self,
        runtime: &MlxRuntime,
        projection: &DenseProjection,
        normed_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = normed_rows.shape()[0];
        Ok(runtime.reshape(
            &projection.apply(runtime, normed_rows)?,
            &[token_count, self.head_count, self.head_dimension],
        )?)
    }
}

/// `[tokens, heads, dimension]` to the `[1, heads, tokens, dimension]`
/// attention reads.
fn head_major(runtime: &MlxRuntime, per_head: &MlxArray) -> Result<MlxArray, MlxRuntimeError> {
    let heads_first = runtime.transpose_axes(per_head, &[1, 0, 2])?;
    Ok(runtime.expand_dims(&heads_first, 0)?)
}

/// Each pair of a head's dimensions `(a, b)` turned to
/// `(a·cos − b·sin, b·cos + a·sin)`, written as the reference writes it,
/// `x·cos + rotated(x)·sin` with `rotated(a, b) = (−b, a)`, in float32.
fn turned(
    runtime: &MlxRuntime,
    per_head: &MlxArray,
    geometry: &PictureGeometry,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = per_head.shape();
    let wide = widened(runtime, per_head)?;
    let pairs = runtime.reshape(&wide, &[shape[0], shape[1], shape[2] / 2, 2])?;
    let pair_shape = pairs.shape();
    let firsts = runtime.slice(
        &pairs,
        &[0, 0, 0, 0],
        &[pair_shape[0], pair_shape[1], pair_shape[2], 1],
        &[1, 1, 1, 1],
    )?;
    let seconds = runtime.slice(&pairs, &[0, 0, 0, 1], &pair_shape, &[1, 1, 1, 1])?;
    let rotated_pairs = runtime.concatenate_axis(&[&runtime.negative(&seconds)?, &firsts], 3)?;
    let rotated = runtime.reshape(&rotated_pairs, &shape)?;
    let turned_rows = runtime.add(
        &runtime.multiply(&wide, &geometry.rotation_cosines)?,
        &runtime.multiply(&rotated, &geometry.rotation_sines)?,
    )?;
    narrowed(runtime, &turned_rows, per_head.dtype())
}

impl WeightArrays for VisionEncoderLayer {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.norm_before_attention.append_weight_arrays(arrays);
        self.query.append_weight_arrays(arrays);
        self.key.append_weight_arrays(arrays);
        self.value.append_weight_arrays(arrays);
        self.attention_output.append_weight_arrays(arrays);
        arrays.push(&self.attention_scale);
        self.norm_before_mlp.append_weight_arrays(arrays);
        self.mlp_up.append_weight_arrays(arrays);
        self.mlp_down.append_weight_arrays(arrays);
        arrays.push(&self.mlp_scale);
    }
}
