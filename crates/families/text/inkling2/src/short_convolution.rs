//! The short causal convolutions that give Inkling its sense of order.
//!
//! Each one reads the current token and the few before it. The rows before
//! a chunk come from the visit's `astro_decoder_state_cache` window, so a
//! prompt read in chunks and a reply written a token at a time see exactly
//! the rows one whole-sequence forward would.

use engine_core::ConvolutionState;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::array_helpers::{float32, float32_scalar};
use crate::layer_weights::AffineProjection;

/// A depthwise convolution with one fixed kernel per channel.
///
/// `rows` is `[1, tokens, channels]` and `kernel` is
/// `[channels, kernel_tokens, 1]`.
pub(crate) fn static_short_convolution(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    kernel: &MlxArray,
    preceding_rows: &mut ConvolutionState,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = rows.shape()[1];
    let channel_count = rows.shape()[2];
    let kernel_tokens = kernel.shape()[1];
    let causal_window = preceding_rows.update(runtime, rows, token_count)?;
    // The reference runs the convolution in the kernel's type and widens
    // only for the residual sum.
    let convolved = runtime.conv1d(
        &runtime.astype(&causal_window, kernel.dtype())?,
        kernel,
        1,
        0,
        1,
        channel_count,
    )?;
    let with_residual = runtime.add(&float32(runtime, &convolved)?, &float32(runtime, rows)?)?;
    let variance_scale = float32_scalar(runtime, (kernel_tokens as f32 + 1.0).sqrt())?;
    let rescaled = runtime.divide(&with_residual, &variance_scale)?;
    Ok(runtime.astype(&rescaled, rows.dtype())?)
}

/// A convolution whose taps are a fixed kernel plus taps each token chooses
/// for each key-value head.
///
/// `rows` is `[1, tokens, channels]`, `tap_source` is `[1, tokens, hidden]`
/// and `static_kernel` is `[kernel_tokens, channels]`.
pub(crate) fn dynamic_short_convolution(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    tap_source: &MlxArray,
    static_kernel: &MlxArray,
    tap_projection: &AffineProjection,
    head_count: i32,
    preceding_rows: &mut ConvolutionState,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = rows.shape()[1];
    let channel_count = rows.shape()[2];
    let kernel_tokens = static_kernel.shape()[0];
    let channels_per_head = channel_count / head_count;
    let taps = convolution_taps(
        runtime,
        tap_source,
        static_kernel,
        tap_projection,
        head_count,
    )?;
    let causal_window = preceding_rows.update(runtime, rows, token_count)?;
    let lagged_rows = lagged_rows(runtime, &causal_window, token_count, kernel_tokens)?;
    let lagged_rows = runtime.reshape(
        &lagged_rows,
        &[1, token_count, head_count, channels_per_head, kernel_tokens],
    )?;
    let convolved = runtime.sum_axis(&runtime.multiply(&lagged_rows, &taps)?, -1, false)?;
    let convolved = runtime.reshape(&convolved, &[1, token_count, channel_count])?;
    let with_residual = runtime.add(&convolved, &float32(runtime, rows)?)?;
    let variance_scale = float32_scalar(runtime, (2.0 * kernel_tokens as f32 + 1.0).sqrt())?;
    let rescaled = runtime.divide(&with_residual, &variance_scale)?;
    Ok(runtime.astype(&rescaled, rows.dtype())?)
}

/// The fixed kernel plus each token's chosen taps;
/// `[1, tokens, head_count, channels_per_head, kernel_tokens]`.
fn convolution_taps(
    runtime: &MlxRuntime,
    tap_source: &MlxArray,
    static_kernel: &MlxArray,
    tap_projection: &AffineProjection,
    head_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = tap_source.shape()[1];
    let kernel_tokens = static_kernel.shape()[0];
    let channels_per_head = static_kernel.shape()[1] / head_count;
    let chosen_taps = float32(runtime, &tap_projection.project(runtime, tap_source)?)?;
    let chosen_taps = runtime.reshape(
        &chosen_taps,
        &[1, token_count, head_count, 1, kernel_tokens],
    )?;
    let fixed_taps = runtime.transpose_axes(&float32(runtime, static_kernel)?, &[1, 0])?;
    let fixed_taps =
        runtime.reshape(&fixed_taps, &[head_count, channels_per_head, kernel_tokens])?;
    Ok(runtime.add(&fixed_taps, &chosen_taps)?)
}

/// For every token, itself and the rows before it, stacked on a new last
/// axis with lag 0 (the token itself) first.
fn lagged_rows(
    runtime: &MlxRuntime,
    causal_window: &MlxArray,
    token_count: i32,
    kernel_tokens: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let channel_count = causal_window.shape()[2];
    let mut rows_by_lag = Vec::with_capacity(kernel_tokens as usize);
    for lag in 0..kernel_tokens {
        let first_row = kernel_tokens - 1 - lag;
        rows_by_lag.push(runtime.slice(
            causal_window,
            &[0, first_row, 0],
            &[1, first_row + token_count, channel_count],
            &[1, 1, 1],
        )?);
    }
    let rows_by_lag_references: Vec<&MlxArray> = rows_by_lag.iter().collect();
    Ok(runtime.stack_axis(&rows_by_lag_references, -1)?)
}
