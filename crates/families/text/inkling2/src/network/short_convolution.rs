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
        if let Some(fused) = try_fixed_conv_residual(
            runtime,
            &causal_window,
            &self.kernel,
            rows.dtype(),
            token_count,
            channel_count,
            kernel_tokens,
        )? {
            return Ok(fused);
        }
        apply_fixed_conv_composed(
            runtime,
            &causal_window,
            &self.kernel,
            rows,
            channel_count,
            kernel_tokens,
        )
    }
}

fn apply_fixed_conv_composed(
    runtime: &MlxRuntime,
    causal_window: &MlxArray,
    kernel: &MlxArray,
    rows: &MlxArray,
    channel_count: i32,
    kernel_tokens: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    // The convolution itself runs in the kernel's compact type; only the
    // residual sum is wide.
    let convolved = runtime.conv1d(
        &narrowed(runtime, causal_window, kernel.dtype())?,
        kernel,
        1,
        0,
        1,
        channel_count,
    )?;
    let with_residual = runtime.add(&widened(runtime, &convolved)?, &widened(runtime, rows)?)?;
    let variance_scale = wide_scalar(runtime, (kernel_tokens as f32 + 1.0).sqrt())?;
    let rescaled = runtime.divide(&with_residual, &variance_scale)?;
    narrowed(runtime, &rescaled, rows.dtype())
}

#[cfg(target_os = "macos")]
thread_local! {
    static FIXED_CONV_RESIDUAL_KERNEL: std::cell::OnceCell<Option<mlx_bridge::MlxMetalKernel>> =
        const { std::cell::OnceCell::new() };
}

#[cfg(target_os = "macos")]
fn try_fixed_conv_residual(
    runtime: &MlxRuntime,
    causal_window: &MlxArray,
    kernel: &MlxArray,
    output_dtype: mlx_bridge::MlxDtype,
    token_count: i32,
    channel_count: i32,
    kernel_tokens: i32,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    use mlx_bridge::{MlxDtype, MlxMetalKernelOutput};
    use model_primitives::metal_kernel_template::dtype as dtype_template_argument;

    let dtype = kernel.dtype();
    let is_supported = matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    ) && causal_window.dtype() == dtype
        && output_dtype == dtype
        && token_count > 0
        && channel_count > 0
        && kernel_tokens > 0
        && causal_window.shape() == [1, token_count + kernel_tokens - 1, channel_count]
        && kernel.shape() == [channel_count, kernel_tokens, 1];
    if !is_supported {
        return Ok(None);
    }
    crate::metal_kernels::with_cached_metal_kernel(
        &FIXED_CONV_RESIDUAL_KERNEL,
        &crate::metal_kernels::ASTRO_FAMILY_INKLING2_FIXED_CONV_RESIDUAL,
        |metal_kernel| {
            let inv_scale =
                runtime.array_from_f32(&[1.0_f32 / (kernel_tokens as f32 + 1.0).sqrt()], &[])?;
            const THREADS_X: i32 = 256;
            let grid_x = ((channel_count + THREADS_X - 1) / THREADS_X) * THREADS_X;
            let outputs = runtime.apply_metal_kernel(
                metal_kernel,
                &[causal_window, kernel, &inv_scale],
                &[MlxMetalKernelOutput::new(
                    vec![1, token_count, channel_count],
                    dtype,
                )],
                [grid_x, token_count, 1],
                [THREADS_X, 1, 1],
                &[dtype_template_argument("T", dtype)],
            )?;
            Ok(outputs.into_iter().next())
        },
    )
}

#[cfg(not(target_os = "macos"))]
fn try_fixed_conv_residual(
    _runtime: &MlxRuntime,
    _causal_window: &MlxArray,
    _kernel: &MlxArray,
    _output_dtype: mlx_bridge::MlxDtype,
    _token_count: i32,
    _channel_count: i32,
    _kernel_tokens: i32,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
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

#[cfg(all(test, target_os = "macos"))]
pub(crate) mod short_convolution_tests {
    use mlx_bridge::MlxDtype;
    use serial_test::file_serial;

    use super::{apply_fixed_conv_composed, try_fixed_conv_residual};
    use crate::network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests::{
        assert_arrays_within_tolerance, test_mlx_runtime,
    };

    #[test]
    #[file_serial]
    fn should_match_composed_fixed_convolution_residual_across_dtypes() {
        let runtime = test_mlx_runtime();
        for dtype in [MlxDtype::BFloat16, MlxDtype::Float16] {
            let tokens = 8_i32;
            let k_conv = 4_i32;
            let channels = 1024_i32;
            let win_len = tokens + k_conv - 1;
            let win_vals: Vec<f32> = (0..(win_len * channels))
                .map(|i| (((i * 19) % 97) as f32 - 48.0) * 0.05)
                .collect();
            let k_vals: Vec<f32> = (0..(channels * k_conv))
                .map(|i| (((i * 13) % 71) as f32 - 35.0) * 0.03)
                .collect();
            let causal_window = runtime
                .astype(
                    &runtime
                        .array_from_f32(&win_vals, &[1, win_len, channels])
                        .expect("win"),
                    dtype,
                )
                .expect("cast win");
            let kernel = runtime
                .astype(
                    &runtime
                        .array_from_f32(&k_vals, &[channels, k_conv, 1])
                        .expect("k"),
                    dtype,
                )
                .expect("cast k");
            let rows = runtime
                .slice(
                    &causal_window,
                    &[0, k_conv - 1, 0],
                    &[1, win_len, channels],
                    &[1, 1, 1],
                )
                .expect("rows");
            let expected = apply_fixed_conv_composed(
                &runtime,
                &causal_window,
                &kernel,
                &rows,
                channels,
                k_conv,
            )
            .expect("composed");
            let actual = try_fixed_conv_residual(
                &runtime,
                &causal_window,
                &kernel,
                dtype,
                tokens,
                channels,
                k_conv,
            )
            .expect("fused")
            .expect("kernel active");
            assert_arrays_within_tolerance(
                &runtime,
                "fixed_conv_residual",
                &expected,
                &actual,
                dtype,
            );
        }
    }
}
