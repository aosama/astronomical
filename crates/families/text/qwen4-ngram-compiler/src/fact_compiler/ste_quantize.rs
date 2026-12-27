//! Differentiable 4-bit affine Straight-Through Estimator (`STE`) in MLX.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};

use crate::error::Qwen4NgramCompilerError;

/// Applies group-wise 4-bit affine fake-quantization with Straight-Through Estimator over `[rows, width]` Float32 rows.
pub fn fake_quantize_affine_4bit_ste(
    context: &MlxBindingsContext,
    rows_f32: &MlxArray,
    group_size: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let shape = rows_f32.shape();
    let row_count = shape[0];
    let width = shape[1];
    let grouped = context.reshape(rows_f32, &[row_count, width / group_size, group_size])?;
    let (scale_bf16, bias_bf16) = compute_bf16_group_scale_and_bias(context, &grouped)?;
    let dequant_flat = snap_grouped_values_to_4bit_grid(
        context,
        &grouped,
        &scale_bf16,
        &bias_bf16,
        row_count,
        width,
    )?;
    let quantization_residual =
        context.stop_gradient(&context.subtract(&dequant_flat, rows_f32)?)?;
    Ok(context.add(rows_f32, &quantization_residual)?)
}

fn compute_bf16_group_scale_and_bias(
    context: &MlxBindingsContext,
    grouped: &MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let (group_min, group_max) = group_min_and_max_last_axis(context, grouped)?;
    let bias_bf16 = round_through_bf16(context, &group_min)?;
    let span = context.subtract(&group_max, &bias_bf16)?;
    let epsilon = context.full(&[], 1e-7_f32, MlxDtype::Float32)?;
    let raw_scale = context.maximum(&context.multiply_scalar(&span, 1.0 / 15.0)?, &epsilon)?;
    let scale_bf16 = round_through_bf16(context, &raw_scale)?;
    Ok((scale_bf16, bias_bf16))
}

fn snap_grouped_values_to_4bit_grid(
    context: &MlxBindingsContext,
    grouped: &MlxArray,
    scale_bf16: &MlxArray,
    bias_bf16: &MlxArray,
    row_count: i32,
    width: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let shifted = context.divide(&context.subtract(grouped, bias_bf16)?, scale_bf16)?;
    let bins = context.clip(&context.round(&shifted, 0)?, 0.0, 15.0)?;
    let dequant_grouped = context.add(&context.multiply(&bins, scale_bf16)?, bias_bf16)?;
    Ok(context.reshape(&dequant_grouped, &[row_count, width])?)
}

fn round_through_bf16(
    context: &MlxBindingsContext,
    values_f32: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let as_bf16 = context.astype(values_f32, MlxDtype::BFloat16)?;
    Ok(context.astype(&as_bf16, MlxDtype::Float32)?)
}

fn group_min_and_max_last_axis(
    context: &MlxBindingsContext,
    grouped: &MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let mut cur_min = grouped.retain()?;
    let mut cur_max = grouped.retain()?;
    while *cur_min.shape().last().unwrap_or(&1) > 1 {
        cur_min = pairwise_halve_last_axis(context, &cur_min, true)?;
        cur_max = pairwise_halve_last_axis(context, &cur_max, false)?;
    }
    Ok((cur_min, cur_max))
}

fn pairwise_halve_last_axis(
    context: &MlxBindingsContext,
    tensor_3d: &MlxArray,
    take_minimum: bool,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let shape = tensor_3d.shape();
    let half = shape[2] / 2;
    let split = context.reshape(tensor_3d, &[shape[0], shape[1], 2, half])?;
    let left = context.slice(
        &split,
        &[0, 0, 0, 0],
        &[shape[0], shape[1], 1, half],
        &[1, 1, 1, 1],
    )?;
    let right = context.slice(
        &split,
        &[0, 0, 1, 0],
        &[shape[0], shape[1], 2, half],
        &[1, 1, 1, 1],
    )?;
    let reduced = if take_minimum {
        context.minimum(&left, &right)?
    } else {
        context.maximum(&left, &right)?
    };
    Ok(context.reshape(&reduced, &[shape[0], shape[1], half])?)
}
