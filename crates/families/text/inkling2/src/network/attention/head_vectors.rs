//! Queries, keys and values as per-head vectors, clipped and scaled.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::network::precision::{narrowed, wide_scalar, widened};
use crate::pack::AttentionShape;

/// Keeps the clip's division finite for a zero vector.
const CLIP_LENGTH_EPSILON: f32 = 1e-6;

/// Clipped keys as `[1, key_value_heads, tokens, head_dimension]`.
pub(super) fn clipped_key_heads(
    runtime: &MlxRuntime,
    keys: &MlxArray,
    shape: &AttentionShape,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(fused) = super::head_l2_clip_kernel::try_head_l2_clip(
        runtime,
        keys,
        shape.key_value_head_count,
        shape.head_dimension,
        None,
        shape.query_key_clip_threshold,
        None,
        shape,
        true,
    )? {
        return Ok(fused);
    }
    clipped_key_heads_composed(runtime, keys, shape)
}

pub(super) fn clipped_key_heads_composed(
    runtime: &MlxRuntime,
    keys: &MlxArray,
    shape: &AttentionShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let per_head = split_heads(runtime, keys, shape.key_value_head_count)?;
    let unit_scale = wide_scalar(runtime, 1.0)?;
    let clipped = length_clipped(
        runtime,
        &per_head,
        &unit_scale,
        shape.query_key_clip_threshold,
    )?;
    Ok(runtime.transpose_axes(&clipped, &[0, 2, 1, 3])?)
}

/// Unit-RMS values as `[1, key_value_heads, tokens, head_dimension]`.
pub(super) fn unit_value_heads(
    runtime: &MlxRuntime,
    values: &MlxArray,
    shape: &AttentionShape,
    rms_norm_epsilon: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(fused) = super::head_l2_clip_kernel::try_head_unit_rms_transpose(
        runtime,
        values,
        shape.key_value_head_count,
        shape.head_dimension,
        rms_norm_epsilon,
    )? {
        return Ok(fused);
    }
    unit_value_heads_composed(runtime, values, shape, rms_norm_epsilon)
}

pub(super) fn unit_value_heads_composed(
    runtime: &MlxRuntime,
    values: &MlxArray,
    shape: &AttentionShape,
    rms_norm_epsilon: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let per_head = split_heads(runtime, values, shape.key_value_head_count)?;
    let normed =
        runtime.rms_norm_without_weight(&widened(runtime, &per_head)?, rms_norm_epsilon)?;
    let normed = narrowed(runtime, &normed, values.dtype())?;
    Ok(runtime.transpose_axes(&normed, &[0, 2, 1, 3])?)
}

/// What the query side is built from.
pub(super) struct QueryProjections<'weights> {
    /// `[1, tokens, query_heads * head_dimension]`.
    pub(super) queries: MlxArray,
    /// `[1, tokens, query_heads * relative_dimension]`.
    pub(super) relative_states: MlxArray,
    pub(super) query_clip_scale: &'weights MlxArray,
    pub(super) relative_clip_scale: &'weights MlxArray,
    pub(super) relative_logits: &'weights MlxArray,
}

pub(super) struct QueryHeads {
    /// `[1, query_heads, tokens, head_dimension]`.
    pub(super) queries: MlxArray,
    /// `[1, tokens, query_heads, relative_extent]`: each query's bias for
    /// every distance it can name.
    pub(super) distance_bias: MlxArray,
}

impl QueryHeads {
    /// `sharpen_from_position` is the first query's absolute position when
    /// queries grow with their position, and `None` when they do not.
    pub(super) fn build(
        runtime: &MlxRuntime,
        projections: &QueryProjections<'_>,
        sharpen_from_position: Option<i32>,
        shape: &AttentionShape,
    ) -> Result<Self, MlxRuntimeError> {
        let head_count = shape.query_head_count;
        let queries = match super::head_l2_clip_kernel::try_head_l2_clip(
            runtime,
            &projections.queries,
            head_count,
            shape.head_dimension,
            Some(projections.query_clip_scale),
            shape.query_key_clip_threshold,
            sharpen_from_position,
            shape,
            true,
        )? {
            Some(fused) => fused,
            None => query_heads_l2_composed(
                runtime,
                &projections.queries,
                head_count,
                projections.query_clip_scale,
                shape.query_key_clip_threshold,
                sharpen_from_position,
                shape,
                true,
            )?,
        };
        let rel_dim = projections.relative_states.shape()[2] / head_count;
        let relative_states = match super::head_l2_clip_kernel::try_head_l2_clip(
            runtime,
            &projections.relative_states,
            head_count,
            rel_dim,
            Some(projections.relative_clip_scale),
            shape.relative_clip_threshold,
            sharpen_from_position,
            shape,
            false,
        )? {
            Some(fused) => fused,
            None => query_heads_l2_composed(
                runtime,
                &projections.relative_states,
                head_count,
                projections.relative_clip_scale,
                shape.relative_clip_threshold,
                sharpen_from_position,
                shape,
                false,
            )?,
        };
        let relative_logits = narrowed(
            runtime,
            projections.relative_logits,
            relative_states.dtype(),
        )?;
        Ok(Self {
            distance_bias: runtime.matmul(&relative_states, &relative_logits)?,
            queries,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn query_heads_l2_composed(
    runtime: &MlxRuntime,
    flat_rows: &MlxArray,
    head_count: i32,
    clip_scale: &MlxArray,
    threshold: f32,
    sharpen_from_position: Option<i32>,
    shape: &AttentionShape,
    transpose_out: bool,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut clipped = length_clipped(
        runtime,
        &split_heads(runtime, flat_rows, head_count)?,
        clip_scale,
        threshold,
    )?;
    if let Some(first_position) = sharpen_from_position {
        let token_count = flat_rows.shape()[1];
        let position_scale = log_position_scale(runtime, first_position, token_count, shape)?;
        clipped = scaled_wide(runtime, &clipped, &position_scale)?;
    }
    if transpose_out {
        Ok(runtime.transpose_axes(&clipped, &[0, 2, 1, 3])?)
    } else {
        Ok(clipped)
    }
}

/// `[1, tokens, 1, 1]`: how much a whole-context query grows with its
/// absolute position. It is 1 up to the floor and grows with the log of
/// the position after it, which keeps attention sharp over long contexts.
pub(super) fn log_position_scale(
    runtime: &MlxRuntime,
    first_position: i32,
    token_count: i32,
    shape: &AttentionShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let positions = runtime.arange_f32(
        f64::from(first_position),
        f64::from(first_position + token_count),
        1.0,
    )?;
    let one = wide_scalar(runtime, 1.0)?;
    let floor = wide_scalar(runtime, shape.log_scaling_floor_tokens)?;
    let alpha = wide_scalar(runtime, shape.log_scaling_alpha)?;
    let floors_passed = runtime.maximum(
        &runtime.divide(&runtime.add(&positions, &one)?, &floor)?,
        &one,
    )?;
    let position_scale = runtime.add(
        &one,
        &runtime.multiply(&alpha, &runtime.log(&floors_passed)?)?,
    )?;
    Ok(runtime.reshape(&position_scale, &[1, token_count, 1, 1])?)
}

fn scaled_wide(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    scale: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let scaled = runtime.multiply(&widened(runtime, rows)?, scale)?;
    narrowed(runtime, &scaled, rows.dtype())
}

/// `[1, tokens, width]` as `[1, tokens, head_count, width / head_count]`.
fn split_heads(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    head_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = rows.shape()[1];
    Ok(runtime.reshape(rows, &[1, token_count, head_count, -1])?)
}

/// Scales each head's vector, then shrinks any whose length passes the
/// threshold back onto it.
fn length_clipped(
    runtime: &MlxRuntime,
    head_vectors: &MlxArray,
    scale: &MlxArray,
    threshold: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let scaled = runtime.multiply(&widened(runtime, head_vectors)?, scale)?;
    let length =
        runtime.sqrt(&runtime.sum_axis(&runtime.multiply(&scaled, &scaled)?, -1, true)?)?;
    let shrink = runtime.minimum(
        &runtime.divide(
            &wide_scalar(runtime, threshold)?,
            &runtime.add(&length, &wide_scalar(runtime, CLIP_LENGTH_EPSILON)?)?,
        )?,
        &wide_scalar(runtime, 1.0)?,
    )?;
    narrowed(
        runtime,
        &runtime.multiply(&scaled, &shrink)?,
        head_vectors.dtype(),
    )
}

#[cfg(test)]
#[path = "head_vectors_tests.rs"]
mod head_vectors_tests;
