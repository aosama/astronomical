//! The short causal convolutions that give the model its sense of order.
//!
//! Each one reads the current token and the few before it. The rows before
//! a chunk come from the window the request's memory keeps, so a prompt
//! read in chunks and a reply written a token at a time see exactly the
//! rows one whole-sequence forward would.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::affine_projection::AffineProjection;
use super::precision::{narrowed, wide_scalar, widened};
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;
use crate::pack::{AttentionSpan, PackDescription};
use crate::request_memory::{ConvolutionWindow, SlotMemory};

/// A depthwise convolution with one fixed kernel per channel.
pub(crate) struct FixedConvolution {
    /// `[channels, kernel_tokens, 1]`.
    kernel: MlxArray,
}

impl FixedConvolution {
    pub(crate) fn load(tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            kernel: tensors.required("conv1d.weight")?,
        })
    }

    /// `rows` is `[1, tokens, channels]`; so is the result.
    pub(crate) fn apply(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
        slot: &mut SlotMemory,
        window: ConvolutionWindow,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = rows.shape()[1];
        let channel_count = rows.shape()[2];
        let kernel_tokens = self.kernel.shape()[1];
        let causal_window = slot.update_convolution(window, runtime, rows, token_count)?;
        // The convolution itself runs in the kernel's compact type; only the
        // residual sum is wide.
        let convolved = runtime.conv1d(
            &narrowed(runtime, &causal_window, self.kernel.dtype())?,
            &self.kernel,
            1,
            0,
            1,
            channel_count,
        )?;
        let with_residual =
            runtime.add(&widened(runtime, &convolved)?, &widened(runtime, rows)?)?;
        let variance_scale = wide_scalar(runtime, (kernel_tokens as f32 + 1.0).sqrt())?;
        let rescaled = runtime.divide(&with_residual, &variance_scale)?;
        narrowed(runtime, &rescaled, rows.dtype())
    }
}

impl WeightArrays for FixedConvolution {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.push(&self.kernel);
    }
}

/// A convolution whose taps are a fixed kernel plus taps each token chooses
/// for each key-value head.
pub(crate) struct ChosenTapConvolution {
    /// `[kernel_tokens, channels]`.
    fixed_kernel: MlxArray,
    tap_projection: AffineProjection,
}

impl ChosenTapConvolution {
    fn load(
        tensors: &TensorScope<'_, '_>,
        description: &PackDescription,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            fixed_kernel: tensors.required("static_weight")?,
            tap_projection: AffineProjection::load(&tensors.scope("weight_proj"), description)?,
        })
    }

    /// `rows` is `[1, tokens, channels]` and `tap_source`, which the taps
    /// are chosen from, is `[1, tokens, hidden]`.
    fn apply(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
        tap_source: &MlxArray,
        head_count: i32,
        slot: &mut SlotMemory,
        window: ConvolutionWindow,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = rows.shape()[1];
        let channel_count = rows.shape()[2];
        let kernel_tokens = self.fixed_kernel.shape()[0];
        let channels_per_head = channel_count / head_count;
        let taps = self.taps(runtime, tap_source, head_count)?;
        let causal_window = slot.update_convolution(window, runtime, rows, token_count)?;
        let lagged_rows = lagged_rows(runtime, &causal_window, token_count, kernel_tokens)?;
        let lagged_rows = runtime.reshape(
            &lagged_rows,
            &[1, token_count, head_count, channels_per_head, kernel_tokens],
        )?;
        let convolved = runtime.sum_axis(&runtime.multiply(&lagged_rows, &taps)?, -1, false)?;
        let convolved = runtime.reshape(&convolved, &[1, token_count, channel_count])?;
        let with_residual = runtime.add(&convolved, &widened(runtime, rows)?)?;
        let variance_scale = wide_scalar(runtime, (2.0 * kernel_tokens as f32 + 1.0).sqrt())?;
        let rescaled = runtime.divide(&with_residual, &variance_scale)?;
        narrowed(runtime, &rescaled, rows.dtype())
    }

    /// The fixed kernel plus each token's chosen taps;
    /// `[1, tokens, head_count, channels_per_head, kernel_tokens]`.
    fn taps(
        &self,
        runtime: &MlxRuntime,
        tap_source: &MlxArray,
        head_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let token_count = tap_source.shape()[1];
        let kernel_tokens = self.fixed_kernel.shape()[0];
        let channels_per_head = self.fixed_kernel.shape()[1] / head_count;
        let chosen_taps = widened(runtime, &self.tap_projection.project(runtime, tap_source)?)?;
        let chosen_taps = runtime.reshape(
            &chosen_taps,
            &[1, token_count, head_count, 1, kernel_tokens],
        )?;
        let fixed_taps = runtime.transpose_axes(&widened(runtime, &self.fixed_kernel)?, &[1, 0])?;
        let fixed_taps =
            runtime.reshape(&fixed_taps, &[head_count, channels_per_head, kernel_tokens])?;
        Ok(runtime.add(&fixed_taps, &chosen_taps)?)
    }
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
    let rows_by_lag_borrowed: Vec<&MlxArray> = rows_by_lag.iter().collect();
    Ok(runtime.stack_axis(&rows_by_lag_borrowed, -1)?)
}

/// The convolution over a layer's keys, or over its values. Which kind a
/// layer has follows its attention span.
pub(crate) enum KeyValueConvolution {
    Fixed(FixedConvolution),
    ChosenTaps(ChosenTapConvolution),
}

impl KeyValueConvolution {
    pub(crate) fn load(
        tensors: &TensorScope<'_, '_>,
        attention_span: AttentionSpan,
        description: &PackDescription,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(match attention_span {
            AttentionSpan::SlidingWindow => Self::Fixed(FixedConvolution::load(tensors)?),
            AttentionSpan::WholeContext => {
                Self::ChosenTaps(ChosenTapConvolution::load(tensors, description)?)
            }
        })
    }

    /// `rows` are the projected keys or values, `[1, tokens, channels]`,
    /// and `stream` is the attention input they were projected from.
    pub(crate) fn apply(
        &self,
        runtime: &MlxRuntime,
        rows: &MlxArray,
        stream: &MlxArray,
        head_count: i32,
        slot: &mut SlotMemory,
        window: ConvolutionWindow,
    ) -> Result<MlxArray, MlxRuntimeError> {
        match self {
            Self::Fixed(convolution) => convolution.apply(runtime, rows, slot, window),
            Self::ChosenTaps(convolution) => {
                convolution.apply(runtime, rows, stream, head_count, slot, window)
            }
        }
    }
}

impl WeightArrays for KeyValueConvolution {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        match self {
            Self::Fixed(convolution) => convolution.append_weight_arrays(arrays),
            Self::ChosenTaps(convolution) => {
                arrays.push(&convolution.fixed_kernel);
                convolution.tap_projection.append_weight_arrays(arrays);
            }
        }
    }
}
