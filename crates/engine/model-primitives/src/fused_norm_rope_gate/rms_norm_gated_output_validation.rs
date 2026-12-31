//! Input geometry and dtype validation shared by token-major and
//! channel-major fused GDN per-head RMSNorm + output-gate Metal launchers.

use mlx_bridge::{MlxArray, MlxDtype};

/// Validated 4D GDN recurrent output + output gate + norm weight geometry shared
/// by token-major and channel-major RMSNorm + output-gate launches.
pub struct ValidatedRmsNormGatedOutputGeometry {
    pub token_count: i32,
    pub value_heads: i32,
    pub head_dim: i32,
    pub total_channels: i32,
    pub activation_dtype: MlxDtype,
    pub weight_dtype: MlxDtype,
}

/// Validates inputs for fused GDN per-head RMSNorm + output-gate kernels.
pub fn validate_rms_norm_gated_output_inputs(
    recurrent_output: &MlxArray,
    output_gate: &MlxArray,
    norm_weight: &MlxArray,
    gate_column_offset: i32,
    require_same_weight_dtype: bool,
    max_unfused_tokens: Option<i32>,
) -> Option<ValidatedRmsNormGatedOutputGeometry> {
    let rec_shape = recurrent_output.shape();
    let (token_count, value_heads, head_dim) =
        parse_recurrent_output_shape(&rec_shape, gate_column_offset)?;
    let total_channels = value_heads.checked_mul(head_dim)?;
    let gate_shape = output_gate.shape();
    let gate_layout_ok = is_valid_rms_norm_gate_layout(
        &gate_shape,
        &rec_shape,
        token_count,
        total_channels,
        gate_column_offset,
        max_unfused_tokens,
    );
    let activation_dtype = recurrent_output.dtype();
    let weight_dtype = norm_weight.dtype();
    let dtypes_ok = are_valid_rms_norm_dtypes(
        activation_dtype,
        output_gate.dtype(),
        weight_dtype,
        require_same_weight_dtype,
    );
    if !gate_layout_ok || !dtypes_ok || norm_weight.shape() != [head_dim] {
        return None;
    }
    Some(ValidatedRmsNormGatedOutputGeometry {
        token_count,
        value_heads,
        head_dim,
        total_channels,
        activation_dtype,
        weight_dtype,
    })
}

pub(super) fn is_supported_half_or_float(dtype: MlxDtype) -> bool {
    matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    )
}

fn parse_recurrent_output_shape(
    rec_shape: &[i32],
    gate_column_offset: i32,
) -> Option<(i32, i32, i32)> {
    if rec_shape.len() != 4 || rec_shape[0] != 1 || gate_column_offset < 0 {
        return None;
    }
    let (token_count, value_heads, head_dim) = (rec_shape[1], rec_shape[2], rec_shape[3]);
    if token_count <= 0 || value_heads <= 0 || head_dim <= 0 {
        return None;
    }
    Some((token_count, value_heads, head_dim))
}

fn is_valid_rms_norm_gate_layout(
    gate_shape: &[i32],
    rec_shape: &[i32],
    token_count: i32,
    total_channels: i32,
    gate_column_offset: i32,
    max_unfused_tokens: Option<i32>,
) -> bool {
    if gate_column_offset == 0 {
        return max_unfused_tokens.is_none_or(|limit| token_count <= limit)
            && gate_shape == rec_shape;
    }
    gate_column_offset
        .checked_add(total_channels)
        .is_some_and(|gate_end| {
            gate_shape.len() == 3
                && gate_shape[0] == 1
                && gate_shape[1] == token_count
                && gate_shape[2] >= gate_end
        })
}

fn are_valid_rms_norm_dtypes(
    activation_dtype: MlxDtype,
    gate_dtype: MlxDtype,
    weight_dtype: MlxDtype,
    require_same_weight_dtype: bool,
) -> bool {
    gate_dtype == activation_dtype
        && is_supported_half_or_float(activation_dtype)
        && is_supported_half_or_float(weight_dtype)
        && (!require_same_weight_dtype || weight_dtype == activation_dtype)
}
