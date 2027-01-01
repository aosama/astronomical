//! Input shape and parameter validation for one Qwen3.5 full-attention step.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;

const FULL_ATTENTION_OPERATION: &str = "apply one Qwen3.5 full-attention step";

#[derive(Clone, Copy)]
pub(in crate::qwen3_5_core::model) struct FullAttentionShape {
    pub(in crate::qwen3_5_core::model) batch_size: i32,
    pub(in crate::qwen3_5_core::model) query_token_count: i32,
    pub(in crate::qwen3_5_core::model) output_dimension: i32,
}

pub(in crate::qwen3_5_core::model) fn validate_full_attention_arguments(
    rotated_queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    output_gate: &MlxArray,
    attention_scale: f32,
) -> Result<FullAttentionShape, MlxRuntimeError> {
    let shape = validate_full_attention_qkv_arguments(
        rotated_queries,
        active_keys,
        active_values,
        attention_scale,
    )?;
    validate_full_attention_output_gate(shape, output_gate)?;
    Ok(shape)
}

pub(in crate::qwen3_5_core::model) fn validate_full_attention_qkv_arguments(
    rotated_queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    attention_scale: f32,
) -> Result<FullAttentionShape, MlxRuntimeError> {
    // Read the layouts once. Attention tensors use four axes in this order:
    // [batch, heads, token_positions, features_per_head].
    let query_shape = rotated_queries.shape();
    let key_shape = active_keys.shape();
    let value_shape = active_values.shape();
    if query_shape.len() != 4 || key_shape.len() != 4 || value_shape.len() != 4 {
        return Err(full_attention_error(
            "rotated queries, active keys, and active values must have rank four",
        ));
    }
    if key_shape != value_shape {
        return Err(full_attention_error(
            "full-attention active keys and values must have identical shapes",
        ));
    }
    let batch_size = query_shape[0];
    let query_head_count = query_shape[1];
    let query_token_count = query_shape[2];
    let head_dimension = query_shape[3];
    if !are_full_attention_dimensions_valid(&query_shape, &key_shape) {
        return Err(full_attention_error(
            "full-attention dimensions must be positive, grouped-query heads must divide evenly, \
             and the active KV view must cover the new query tokens",
        ));
    }
    let output_dimension = query_head_count
        .checked_mul(head_dimension)
        .ok_or_else(|| full_attention_error("full-attention output dimension overflowed"))?;
    if !attention_scale.is_finite() || attention_scale <= 0.0 {
        return Err(full_attention_error("full-attention scale is invalid"));
    }
    Ok(FullAttentionShape {
        batch_size,
        query_token_count,
        output_dimension,
    })
}

fn are_full_attention_dimensions_valid(query_shape: &[i32], key_shape: &[i32]) -> bool {
    let [
        batch_size,
        query_head_count,
        query_token_count,
        head_dimension,
    ] = [
        query_shape[0],
        query_shape[1],
        query_shape[2],
        query_shape[3],
    ];
    let [
        key_batch,
        key_value_head_count,
        active_key_value_token_count,
        key_head_dim,
    ] = [key_shape[0], key_shape[1], key_shape[2], key_shape[3]];
    let positive_dimensions = [
        batch_size,
        query_token_count,
        query_head_count,
        head_dimension,
        key_value_head_count,
    ]
    .into_iter()
    .all(|dimension| dimension > 0);
    positive_dimensions
        && key_batch == batch_size
        && key_head_dim == head_dimension
        && query_head_count % key_value_head_count == 0
        && active_key_value_token_count >= query_token_count
}

pub(in crate::qwen3_5_core::model) fn validate_full_attention_output_gate(
    shape: FullAttentionShape,
    output_gate: &MlxArray,
) -> Result<(), MlxRuntimeError> {
    if output_gate.shape()
        != [
            shape.batch_size,
            shape.query_token_count,
            shape.output_dimension,
        ]
    {
        return Err(full_attention_error(
            "full-attention output gate shape is incompatible with query heads",
        ));
    }
    Ok(())
}

fn full_attention_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: FULL_ATTENTION_OPERATION,
        description: description.to_owned(),
    }
}
