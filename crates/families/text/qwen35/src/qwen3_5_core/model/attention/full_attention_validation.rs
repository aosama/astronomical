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
    let key_value_head_count = key_shape[1];
    let active_key_value_token_count = key_shape[2];
    if batch_size <= 0
        || query_token_count <= 0
        || query_head_count <= 0
        || head_dimension <= 0
        || key_value_head_count <= 0
        || key_shape[0] != batch_size
        || key_shape[3] != head_dimension
        || query_head_count % key_value_head_count != 0
        || active_key_value_token_count < query_token_count
    {
        return Err(full_attention_error(
            "full-attention dimensions must be positive, grouped-query heads must divide evenly, \
             and the active KV view must cover the new query tokens",
        ));
    }
    let output_dimension = query_head_count
        .checked_mul(head_dimension)
        .ok_or_else(|| full_attention_error("full-attention output dimension overflowed"))?;
    if output_gate.shape() != [batch_size, query_token_count, output_dimension] {
        return Err(full_attention_error(
            "full-attention output gate shape is incompatible with query heads",
        ));
    }
    if !attention_scale.is_finite() || attention_scale <= 0.0 {
        return Err(full_attention_error("full-attention scale is invalid"));
    }
    Ok(FullAttentionShape {
        batch_size,
        query_token_count,
        output_dimension,
    })
}

fn full_attention_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: FULL_ATTENTION_OPERATION,
        description: description.to_owned(),
    }
}
