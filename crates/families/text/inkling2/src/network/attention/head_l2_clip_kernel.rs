//! First-class Metal kernel for Inkling-2 per-head L2-norm clipping +
//! optional log-position scaling + optional `[1, T, H, D] -> [1, H, T, D]`
//! contiguous transpose (`astro_family_inkling2_head_l2_clip`).

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::pack::AttentionShape;

#[cfg(target_os = "macos")]
thread_local! {
    static HEAD_L2_CLIP_KERNEL: std::cell::OnceCell<Option<mlx_bridge::MlxMetalKernel>> =
        const { std::cell::OnceCell::new() };
}

/// Runs fused `head_l2_clip` on `[1, T, H * D]` (projected flat rows),
/// emitting `[1, H, T, D]` when `transpose_out` is `true` or `[1, T, H, D]`
/// when `false`. Returns `Ok(None)` when shape or dtype falls outside the
/// compiled Inkling-2 specializations.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_head_l2_clip(
    runtime: &MlxRuntime,
    flat_rows: &MlxArray,
    head_count: i32,
    head_dim: i32,
    scale_matrix: Option<&MlxArray>,
    threshold: f32,
    sharpen_from_position: Option<i32>,
    shape: &AttentionShape,
    transpose_out: bool,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    use mlx_bridge::{MlxDtype, MlxMetalKernelOutput};
    use model_primitives::metal_kernel_template::{
        dtype as dtype_template_argument, integer as integer_template_argument,
    };

    let dtype = flat_rows.dtype();
    let in_shape = flat_rows.shape();
    let is_supported = matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        && matches!(
            (head_count, head_dim, scale_matrix.is_some(), transpose_out),
            (24, 128, true, true) | (8, 128, false, true) | (24, 16, true, false)
        )
        && in_shape.len() == 3
        && in_shape[0] == 1
        && in_shape[1] > 0
        && in_shape[2] == head_count * head_dim;
    if !is_supported {
        return Ok(None);
    }
    let token_count = in_shape[1];
    let scale_array = match scale_matrix {
        Some(matrix) if matrix.dtype() == dtype && matrix.shape() == [head_count, head_dim] => {
            matrix.retain()?
        }
        Some(_) => return Ok(None),
        None => runtime.astype(&runtime.array_from_f32(&[1.0], &[1])?, dtype)?,
    };

    crate::metal_kernels::with_cached_metal_kernel(
        &HEAD_L2_CLIP_KERNEL,
        &crate::metal_kernels::ASTRO_FAMILY_INKLING2_HEAD_L2_CLIP,
        |kernel| {
            let threshold_arr = runtime.array_from_f32(&[threshold], &[])?;
            let first_pos = runtime.array_from_i32(&[sharpen_from_position.unwrap_or(0)], &[])?;
            let log_floor = runtime.array_from_f32(&[shape.log_scaling_floor_tokens], &[])?;
            let log_alpha = runtime.array_from_f32(&[shape.log_scaling_alpha], &[])?;
            let apply_log =
                runtime.array_from_i32(&[i32::from(sharpen_from_position.is_some())], &[])?;
            let out_shape = if transpose_out {
                vec![1, head_count, token_count, head_dim]
            } else {
                vec![1, token_count, head_count, head_dim]
            };
            let outputs = runtime.apply_metal_kernel(
                kernel,
                &[
                    flat_rows,
                    &scale_array,
                    &threshold_arr,
                    &first_pos,
                    &log_floor,
                    &log_alpha,
                    &apply_log,
                ],
                &[MlxMetalKernelOutput::new(out_shape, dtype)],
                [32, head_count, token_count],
                [32, 1, 1],
                &[
                    dtype_template_argument("T", dtype),
                    integer_template_argument("H", head_count),
                    integer_template_argument("D", head_dim),
                    integer_template_argument("SCALE_IS_MATRIX", i32::from(scale_matrix.is_some())),
                    integer_template_argument("TRANSPOSE_OUT", i32::from(transpose_out)),
                ],
            )?;
            Ok(outputs.into_iter().next())
        },
    )
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_head_l2_clip(
    _runtime: &MlxRuntime,
    _flat_rows: &MlxArray,
    _head_count: i32,
    _head_dim: i32,
    _scale_matrix: Option<&MlxArray>,
    _threshold: f32,
    _sharpen_from_position: Option<i32>,
    _shape: &AttentionShape,
    _transpose_out: bool,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
}

#[cfg(test)]
#[path = "head_l2_clip_kernel_tests.rs"]
mod head_l2_clip_kernel_tests;
