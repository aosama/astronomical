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

#[cfg(target_os = "macos")]
struct HeadL2ClipLaunch<'input> {
    flat_rows: &'input MlxArray,
    scale_array: MlxArray,
    head_count: i32,
    head_dim: i32,
    token_count: i32,
    threshold_or_eps: f32,
    first_pos: i32,
    log_floor: f32,
    log_alpha: f32,
    apply_log: i32,
    scale_is_matrix: i32,
    transpose_out: bool,
    unit_rms: i32,
}

#[cfg(target_os = "macos")]
fn launch_head_l2_clip_kernel(
    runtime: &MlxRuntime,
    launch: HeadL2ClipLaunch<'_>,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    use mlx_bridge::MlxMetalKernelOutput;
    use model_primitives::metal_kernel_template::{
        dtype as dtype_template_argument, integer as integer_template_argument,
    };

    let dtype = launch.flat_rows.dtype();
    let out_shape = if launch.transpose_out {
        vec![1, launch.head_count, launch.token_count, launch.head_dim]
    } else {
        vec![1, launch.token_count, launch.head_count, launch.head_dim]
    };
    crate::metal_kernels::with_cached_metal_kernel(
        &HEAD_L2_CLIP_KERNEL,
        &crate::metal_kernels::ASTRO_FAMILY_INKLING2_HEAD_L2_CLIP,
        |kernel| {
            let threshold_arr = runtime.array_from_f32(&[launch.threshold_or_eps], &[])?;
            let first_pos = runtime.array_from_i32(&[launch.first_pos], &[])?;
            let log_floor = runtime.array_from_f32(&[launch.log_floor], &[])?;
            let log_alpha = runtime.array_from_f32(&[launch.log_alpha], &[])?;
            let apply_log = runtime.array_from_i32(&[launch.apply_log], &[])?;
            let outputs = runtime.apply_metal_kernel(
                kernel,
                &[
                    launch.flat_rows,
                    &launch.scale_array,
                    &threshold_arr,
                    &first_pos,
                    &log_floor,
                    &log_alpha,
                    &apply_log,
                ],
                &[MlxMetalKernelOutput::new(out_shape, dtype)],
                [32, launch.head_count, launch.token_count],
                [32, 1, 1],
                &[
                    dtype_template_argument("T", dtype),
                    integer_template_argument("H", launch.head_count),
                    integer_template_argument("D", launch.head_dim),
                    integer_template_argument("SCALE_IS_MATRIX", launch.scale_is_matrix),
                    integer_template_argument("TRANSPOSE_OUT", i32::from(launch.transpose_out)),
                    integer_template_argument("UNIT_RMS", launch.unit_rms),
                ],
            )?;
            Ok(outputs.into_iter().next())
        },
    )
}

#[cfg(target_os = "macos")]
fn supported_flat_rows_token_count(
    flat_rows: &MlxArray,
    head_count: i32,
    head_dim: i32,
) -> Option<i32> {
    let dtype = flat_rows.dtype();
    let in_shape = flat_rows.shape();
    let valid = matches!(
        dtype,
        mlx_bridge::MlxDtype::BFloat16 | mlx_bridge::MlxDtype::Float16
    ) && in_shape.len() == 3
        && in_shape[0] == 1
        && in_shape[1] > 0
        && in_shape[2] == head_count * head_dim;
    valid.then(|| in_shape[1])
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
    let is_compiled_shape = matches!(
        (head_count, head_dim, scale_matrix.is_some(), transpose_out),
        (24, 128, true, true) | (8, 128, false, true) | (24, 16, true, false)
    );
    let Some(token_count) = is_compiled_shape
        .then(|| supported_flat_rows_token_count(flat_rows, head_count, head_dim))
        .flatten()
    else {
        return Ok(None);
    };
    let dtype = flat_rows.dtype();
    let scale_array = match scale_matrix {
        Some(matrix) if matrix.dtype() == dtype && matrix.shape() == [head_count, head_dim] => {
            matrix.retain()?
        }
        Some(_) => return Ok(None),
        None => runtime.astype(&runtime.array_from_f32(&[1.0], &[1])?, dtype)?,
    };
    launch_head_l2_clip_kernel(
        runtime,
        HeadL2ClipLaunch {
            flat_rows,
            scale_array,
            head_count,
            head_dim,
            token_count,
            threshold_or_eps: threshold,
            first_pos: sharpen_from_position.unwrap_or(0),
            log_floor: shape.log_scaling_floor_tokens,
            log_alpha: shape.log_scaling_alpha,
            apply_log: i32::from(sharpen_from_position.is_some()),
            scale_is_matrix: i32::from(scale_matrix.is_some()),
            transpose_out,
            unit_rms: 0,
        },
    )
}

/// Runs fused per-head unit-RMS normalization + `[1, T, H, D] -> [1, H, T, D]`
/// row-contiguous transpose for Inkling-2 attention values, replacing 5 unfused
/// ops and guaranteeing contiguous KV storage with zero hidden copies in SDPA.
#[cfg(target_os = "macos")]
pub(super) fn try_head_unit_rms_transpose(
    runtime: &MlxRuntime,
    flat_rows: &MlxArray,
    head_count: i32,
    head_dim: i32,
    rms_norm_epsilon: f32,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    let Some(token_count) = (head_count == 8 && head_dim == 128)
        .then(|| supported_flat_rows_token_count(flat_rows, head_count, head_dim))
        .flatten()
    else {
        return Ok(None);
    };
    let scale_array = runtime.astype(&runtime.array_from_f32(&[1.0], &[1])?, flat_rows.dtype())?;
    let launch = HeadL2ClipLaunch {
        flat_rows,
        scale_array,
        head_count,
        head_dim,
        token_count,
        threshold_or_eps: rms_norm_epsilon,
        first_pos: 0,
        log_floor: 1.0,
        log_alpha: 0.0,
        apply_log: 0,
        scale_is_matrix: 0,
        transpose_out: true,
        unit_rms: 1,
    };
    launch_head_l2_clip_kernel(runtime, launch)
}

#[cfg(not(target_os = "macos"))]
pub(super) fn try_head_unit_rms_transpose(
    _runtime: &MlxRuntime,
    _flat_rows: &MlxArray,
    _head_count: i32,
    _head_dim: i32,
    _rms_norm_epsilon: f32,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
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
