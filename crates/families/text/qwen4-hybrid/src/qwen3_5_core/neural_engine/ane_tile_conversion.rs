//! Channel-major fp16 tile preparation, per-token `PreScaledW8A8` scaling, and
//! token-major conversion (with optional fused residual addition and partial
//! tail-tile truncation) shared by Qwen4 ANE prefill engines.

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::mlx_hand_off::channel_major_tiles_fp16;
use runtime_integration::MlxRuntime;

use crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels;

/// Shared tile preparation for ANE prefill engines (`Mixer OUT`,
/// `Shared Expert`, `Attention-IN`, and `in_proj_z`): formats `input` into
/// row-contiguous `[tile_count, channels, tile_width]` fp16 and optionally
/// rescales each token into `[-1, 1]` for `PreScaledW8A8`.
pub(crate) fn prepare_channel_major_tiles_and_peaks(
    runtime: &MlxRuntime,
    kernels: Option<&MixerOutChannelMajorKernels>,
    input: &MlxArray,
    tile_width: usize,
    is_channel_major_fp16: bool,
    is_pre_scaled_w8a8: bool,
) -> Result<(MlxArray, Option<MlxArray>), String> {
    if !is_channel_major_fp16
        && let Some(kernels) = kernels
        && let Some(fused) = kernels
            .try_token_major_to_channel_major_fp16(
                runtime,
                input,
                tile_width as i32,
                is_pre_scaled_w8a8,
            )
            .map_err(|error| error.to_string())?
    {
        return Ok(fused);
    }
    let base_tiles = if is_channel_major_fp16 {
        input.retain().map_err(|error| error.to_string())?
    } else {
        let padded_input = pad_unaligned_tokens_to_tile_width(runtime, input, tile_width as i32)?;
        channel_major_tiles_fp16(
            runtime,
            padded_input.as_ref().unwrap_or(input),
            tile_width as i32,
        )
        .map_err(|error| error.to_string())?
    };
    if !is_pre_scaled_w8a8 {
        return Ok((base_tiles, None));
    }
    if let Some(kernels) = kernels
        && let Some((unit_scaled, token_peaks)) = kernels
            .try_channel_major_fp16_unit_scale(runtime, &base_tiles)
            .map_err(|error| error.to_string())?
    {
        return Ok((unit_scaled, Some(token_peaks)));
    }
    normalize_tiles_unit_peak_mlx(runtime, &base_tiles)
}

fn pad_unaligned_tokens_to_tile_width(
    runtime: &MlxRuntime,
    input: &MlxArray,
    tile_width_i32: i32,
) -> Result<Option<MlxArray>, String> {
    let shape = input.shape();
    if shape.len() != 3
        || shape[0] != 1
        || shape[1] <= 0
        || tile_width_i32 <= 0
        || shape[1] % tile_width_i32 == 0
    {
        return Ok(None);
    }
    let pad_tokens = tile_width_i32 - (shape[1] % tile_width_i32);
    let zeros = runtime
        .zeros(&[1, pad_tokens, shape[2]], input.dtype())
        .map_err(|error| error.to_string())?;
    runtime
        .concatenate_axis(&[input, &zeros], 1)
        .map(Some)
        .map_err(|error| error.to_string())
}

/// Shared channel-major fp16 `[tile_count, output_channels, tile_width]` to
/// token-major `[1, tile_count * tile_width, output_channels]` converter with
/// optional fused per-token peak restoration for `PreScaledW8A8`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_channel_major_tiles_to_token_major(
    runtime: &MlxRuntime,
    kernels: Option<&MixerOutChannelMajorKernels>,
    channel_major_fp16: &MlxArray,
    token_peaks: Option<&MlxArray>,
    output_channels: usize,
    tile_count: usize,
    tile_width: usize,
    result_dtype: MlxDtype,
) -> Result<MlxArray, String> {
    convert_channel_major_tiles_to_token_major_with_residual(
        runtime,
        kernels,
        channel_major_fp16,
        token_peaks,
        None,
        output_channels,
        tile_count,
        tile_width,
        result_dtype,
    )
}

/// Like [`convert_channel_major_tiles_to_token_major`], optionally fusing
/// `residual + converted` into the same Metal pass (`ADD_RESIDUAL = 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_channel_major_tiles_to_token_major_with_residual(
    runtime: &MlxRuntime,
    kernels: Option<&MixerOutChannelMajorKernels>,
    channel_major_fp16: &MlxArray,
    token_peaks: Option<&MlxArray>,
    residual: Option<&MlxArray>,
    output_channels: usize,
    tile_count: usize,
    tile_width: usize,
    result_dtype: MlxDtype,
) -> Result<MlxArray, String> {
    convert_channel_major_tiles_to_token_major_for_valid_tokens(
        runtime,
        kernels,
        channel_major_fp16,
        token_peaks,
        residual,
        output_channels,
        tile_count,
        tile_width,
        tile_count.saturating_mul(tile_width),
        result_dtype,
    )
}

/// Converts channel-major fp16 tiles back to `[1, valid_token_count, output_channels]`
/// with optional `PreScaledW8A8` peak restoration and fused `residual` addition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_channel_major_tiles_to_token_major_for_valid_tokens(
    runtime: &MlxRuntime,
    kernels: Option<&MixerOutChannelMajorKernels>,
    channel_major_fp16: &MlxArray,
    token_peaks: Option<&MlxArray>,
    residual: Option<&MlxArray>,
    output_channels: usize,
    tile_count: usize,
    tile_width: usize,
    valid_token_count: usize,
    result_dtype: MlxDtype,
) -> Result<MlxArray, String> {
    let total_tokens = (tile_count * tile_width) as i32;
    let valid_tokens_i32 = i32::try_from(valid_token_count)
        .unwrap_or(total_tokens)
        .clamp(1, total_tokens);
    let sliced_peaks = slice_token_peaks_prefix(runtime, token_peaks, tile_count, tile_width)?;
    let effective_peaks = sliced_peaks.as_ref().or(token_peaks);
    if let Some(kernels) = kernels {
        if let Some(transposed) = kernels
            .try_channel_major_tiles_to_token_major_for_valid_tokens(
                runtime,
                channel_major_fp16,
                effective_peaks,
                residual,
                valid_tokens_i32,
                result_dtype,
            )
            .map_err(|error| error.to_string())?
        {
            return Ok(transposed);
        }
        if residual.is_some()
            && let Some(transposed) = kernels
                .try_channel_major_tiles_to_token_major_for_valid_tokens(
                    runtime,
                    channel_major_fp16,
                    effective_peaks,
                    None,
                    valid_tokens_i32,
                    result_dtype,
                )
                .map_err(|error| error.to_string())?
        {
            return add_optional_residual(runtime, residual, transposed);
        }
    }
    convert_channel_major_tiles_mlx_fallback(
        runtime,
        channel_major_fp16,
        effective_peaks,
        residual,
        output_channels as i32,
        total_tokens,
        valid_tokens_i32,
        result_dtype,
    )
}

fn slice_token_peaks_prefix(
    runtime: &MlxRuntime,
    token_peaks: Option<&MlxArray>,
    tile_count: usize,
    tile_width: usize,
) -> Result<Option<MlxArray>, String> {
    match token_peaks {
        Some(peaks) if peaks.shape().first().copied() != Some(tile_count as i32) => runtime
            .slice(
                peaks,
                &[0, 0],
                &[tile_count as i32, tile_width as i32],
                &[1, 1],
            )
            .map(Some)
            .map_err(|error| error.to_string()),
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn convert_channel_major_tiles_mlx_fallback(
    runtime: &MlxRuntime,
    channel_major_fp16: &MlxArray,
    effective_peaks: Option<&MlxArray>,
    residual: Option<&MlxArray>,
    output_channels: i32,
    total_tokens: i32,
    valid_tokens: i32,
    result_dtype: MlxDtype,
) -> Result<MlxArray, String> {
    let tokens_first = runtime
        .transpose_axes(channel_major_fp16, &[0, 2, 1])
        .map_err(|error| error.to_string())?;
    let reshaped = runtime
        .reshape(&tokens_first, &[1, total_tokens, output_channels])
        .map_err(|error| error.to_string())?;
    let scaled = match effective_peaks {
        Some(peaks) => {
            let peaks_3d = runtime
                .reshape(peaks, &[1, total_tokens, 1])
                .map_err(|error| error.to_string())?;
            runtime
                .multiply(
                    &runtime
                        .astype(&reshaped, MlxDtype::Float32)
                        .map_err(|error| error.to_string())?,
                    &peaks_3d,
                )
                .map_err(|error| error.to_string())?
        }
        None => reshaped,
    };
    let converted = if scaled.dtype() == result_dtype {
        scaled
    } else {
        runtime
            .astype(&scaled, result_dtype)
            .map_err(|error| error.to_string())?
    };
    let truncated = if valid_tokens < total_tokens {
        runtime
            .slice(
                &converted,
                &[0, 0, 0],
                &[1, valid_tokens, output_channels],
                &[1, 1, 1],
            )
            .map_err(|error| error.to_string())?
    } else {
        converted
    };
    add_optional_residual(runtime, residual, truncated)
}

fn add_optional_residual(
    runtime: &MlxRuntime,
    residual: Option<&MlxArray>,
    tensor: MlxArray,
) -> Result<MlxArray, String> {
    match residual {
        Some(res) => runtime.add(res, &tensor).map_err(|error| error.to_string()),
        None => Ok(tensor),
    }
}

/// Converts cumulative per-layer offloaded token invocations into prompt tokens
/// offloaded across the full decoder stack so status surfaces match prompt length.
pub(crate) fn offloaded_prompt_tokens_from_layer_tokens(
    offloaded_layer_tokens: u64,
    layer_count: usize,
) -> u64 {
    let layers = u64::try_from(layer_count.max(1)).unwrap_or(1);
    offloaded_layer_tokens / layers
}

/// Composed MLX fallback for per-token peak extraction and `[-1, 1]` fp16
/// rescaling when Metal kernels are unavailable.
fn normalize_tiles_unit_peak_mlx(
    runtime: &MlxRuntime,
    base_tiles: &MlxArray,
) -> Result<(MlxArray, Option<MlxArray>), String> {
    let abs_tiles = runtime.abs(base_tiles).map_err(|error| error.to_string())?;
    let max_per_token = runtime
        .max_axis(&abs_tiles, 1, true)
        .map_err(|error| error.to_string())?;
    let floor = runtime
        .array_from_f32(&[1.0_f32 / 1024.0_f32], &[1])
        .map_err(|error| error.to_string())?;
    let max_f32 = runtime
        .astype(&max_per_token, MlxDtype::Float32)
        .map_err(|error| error.to_string())?;
    let safe_peak = runtime
        .maximum(&max_f32, &floor)
        .map_err(|error| error.to_string())?;
    let base_f32 = runtime
        .astype(base_tiles, MlxDtype::Float32)
        .map_err(|error| error.to_string())?;
    let scaled_f32 = runtime
        .divide(&base_f32, &safe_peak)
        .map_err(|error| error.to_string())?;
    let unit_scaled = runtime
        .astype(&scaled_f32, MlxDtype::Float16)
        .map_err(|error| error.to_string())?;
    let peak_shape = safe_peak.shape();
    let token_peaks = runtime
        .reshape(&safe_peak, &[peak_shape[0], peak_shape[2]])
        .map_err(|error| error.to_string())?;
    Ok((unit_scaled, Some(token_peaks)))
}
