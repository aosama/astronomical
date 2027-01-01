//! Apple Neural Engine Thermal Offload implementation of [`MixerOutEngine`]
//! backed by a compiled multifunction `mixer_out.mlmodelc` package (issue #3661),
//! plus shared channel-major fp16 tile preparation, conversion, and synchronous
//! handoff utilities reused by `Attention-IN`, `Shared Expert`, and `in_proj_z`
//! (#3662).

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::decoder_run::mixer_out_runner::{
    MixerOutRunner, MixerOutTileTimings, TiledFp16LayerRunner, TiledFp16Run,
};
use neural_engine::documents::mixer_out::MixerOutShape;
use neural_engine::mlx_hand_off::{
    channel_major_tiles_fp16, evaluated_fp16_tile_slice, upload_channel_major_tiles_as_token_major,
};
use neural_engine::page_aligned_fp16_pool::PageAlignedFp16Pool;
use runtime_integration::MlxRuntime;

use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    MixerOutEngine, MixerOutOffloadTelemetry, MixerOutTileRequest,
};
use crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels;

/// Shared single-thread microsecond and token counters for synchronous ANE
/// prefill offload engines (`Mixer OUT` and `Attention-IN`).
#[derive(Debug, Default)]
pub(crate) struct TiledOffloadCounters {
    pub(crate) offloaded_layer_invocations: Cell<u64>,
    /// Cumulative tokens summed across individual layer calls; divided by
    /// `layer_count` when snapshotted so status reports prompt tokens once.
    pub(crate) offloaded_layer_tokens: Cell<u64>,
    pub(crate) total_gpu_eval_microseconds: Cell<u64>,
    pub(crate) total_write_input_microseconds: Cell<u64>,
    pub(crate) total_ane_predict_microseconds: Cell<u64>,
    pub(crate) total_read_output_microseconds: Cell<u64>,
    pub(crate) total_handoff_microseconds: Cell<u64>,
}

impl TiledOffloadCounters {
    pub(crate) fn record_invocation(
        &self,
        tile_token_total: usize,
        gpu_eval_us: u64,
        timings: MixerOutTileTimings,
        total_handoff_us: u64,
    ) {
        self.offloaded_layer_invocations
            .set(self.offloaded_layer_invocations.get().saturating_add(1));
        self.offloaded_layer_tokens.set(
            self.offloaded_layer_tokens
                .get()
                .saturating_add(tile_token_total as u64),
        );
        self.total_gpu_eval_microseconds.set(
            self.total_gpu_eval_microseconds
                .get()
                .saturating_add(gpu_eval_us),
        );
        self.total_write_input_microseconds.set(
            self.total_write_input_microseconds
                .get()
                .saturating_add(timings.write_input_microseconds),
        );
        self.total_ane_predict_microseconds.set(
            self.total_ane_predict_microseconds
                .get()
                .saturating_add(timings.predict_microseconds),
        );
        self.total_read_output_microseconds.set(
            self.total_read_output_microseconds
                .get()
                .saturating_add(timings.read_output_microseconds),
        );
        self.total_handoff_microseconds.set(
            self.total_handoff_microseconds
                .get()
                .saturating_add(total_handoff_us),
        );
    }
}

/// Shared state owned by synchronous tiled ANE offload engines (`Mixer OUT`
/// and `Attention-IN`): pooled page-aligned output slabs, Metal transpose
/// kernels, ephemeral compile cleanup, pause/failure state, and counters.
#[derive(Debug)]
pub(crate) struct SyncOffloadState {
    pub(crate) output_slab_pool: Arc<PageAlignedFp16Pool>,
    pub(crate) output_transpose_kernels: Option<MixerOutChannelMajorKernels>,
    pub(crate) tile_token_count: usize,
    pub(crate) layer_count: usize,
    pub(crate) is_pre_scaled_w8a8: bool,
    ephemeral_compile_directory: Option<PathBuf>,
    pub(crate) is_paused: Cell<bool>,
    pub(crate) vision_in_flight_count: Arc<AtomicUsize>,
    pub(crate) has_failed: Cell<bool>,
    pub(crate) fail_closed: bool,
    pub(crate) counters: TiledOffloadCounters,
}

impl SyncOffloadState {
    pub(crate) fn new(
        runtime: &MlxRuntime,
        tile_token_count: usize,
        layer_count: usize,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Self {
        Self {
            output_slab_pool: PageAlignedFp16Pool::new(),
            output_transpose_kernels: MixerOutChannelMajorKernels::declare(runtime).ok(),
            tile_token_count,
            layer_count,
            is_pre_scaled_w8a8,
            ephemeral_compile_directory: None,
            is_paused: Cell::new(false),
            vision_in_flight_count: Arc::new(AtomicUsize::new(0)),
            has_failed: Cell::new(false),
            fail_closed,
            counters: TiledOffloadCounters::default(),
        }
    }

    pub(crate) fn set_vision_in_flight_counter(&mut self, counter: Arc<AtomicUsize>) {
        self.vision_in_flight_count = counter;
    }

    pub(crate) fn can_accept_tokens(&self, token_count: i32) -> bool {
        !self.has_failed.get()
            && !self.is_paused.get()
            && self.vision_in_flight_count.load(Ordering::Acquire) == 0
            && usize::try_from(token_count).is_ok_and(|tokens| tokens >= self.tile_token_count)
    }

    pub(crate) fn set_ephemeral_compile_directory(&mut self, directory: Option<PathBuf>) {
        self.ephemeral_compile_directory = directory;
    }

    pub(crate) fn cleanup_ephemeral_directory(&mut self) {
        self.output_slab_pool.clear();
        if let Some(ephemeral_dir) = self.ephemeral_compile_directory.take() {
            let _ = std::fs::remove_dir_all(ephemeral_dir);
        }
    }

    pub(crate) fn telemetry_snapshot(
        &self,
        loaded_layer_count: usize,
    ) -> crate::qwen3_5_core::model::attention::mixer_out_engine::AnePrefillEngineTelemetry {
        let c = &self.counters;
        crate::qwen3_5_core::model::attention::mixer_out_engine::AnePrefillEngineTelemetry {
            tile_token_count: self.tile_token_count,
            layer_count: self.layer_count,
            loaded_layer_count,
            offloaded_layer_invocations: c.offloaded_layer_invocations.get(),
            offloaded_tokens: offloaded_prompt_tokens_from_layer_tokens(
                c.offloaded_layer_tokens.get(),
                self.layer_count,
            ),
            total_gpu_eval_microseconds: c.total_gpu_eval_microseconds.get(),
            total_cb1_wait_microseconds: 0,
            total_write_input_microseconds: c.total_write_input_microseconds.get(),
            total_ane_predict_microseconds: c.total_ane_predict_microseconds.get(),
            total_read_output_microseconds: c.total_read_output_microseconds.get(),
            total_join_wait_microseconds: 0,
            total_handoff_microseconds: c.total_handoff_microseconds.get(),
        }
    }
}

macro_rules! delegate_ane_ephemeral_and_vision_builders {
    ($struct_ty:ty, $field:ident) => {
        impl $struct_ty {
            /// Attaches an ephemeral compile directory to be removed when dropped.
            pub fn with_ephemeral_compile_directory(
                mut self,
                directory: Option<std::path::PathBuf>,
            ) -> Self {
                self.$field.set_ephemeral_compile_directory(directory);
                self
            }

            /// Shares the model's background ANE vision in-flight counter so
            /// text-prefill ANE slices pause automatically while vision runs (#3689).
            pub fn with_vision_in_flight_counter(
                mut self,
                counter: std::sync::Arc<std::sync::atomic::AtomicUsize>,
            ) -> Self {
                self.$field.set_vision_in_flight_counter(counter);
                self
            }
        }
    };
}
pub(super) use delegate_ane_ephemeral_and_vision_builders;

macro_rules! delegate_sync_offload_lifecycle {
    ($struct_ty:ty) => {
        crate::qwen3_5_core::neural_engine::neural_engine_mixer_out_offload::delegate_ane_ephemeral_and_vision_builders!($struct_ty, state);

        impl $struct_ty {
            /// Eagerly loads all multifunction layer entry points up front.
            pub fn load_all_layers(&self) -> Result<(), String> {
                self.runner
                    .borrow_mut()
                    .load_all_layers()
                    .map_err(|error| error.to_string())
            }

            /// Eagerly loads all multifunction layer entry points up front,
            /// reporting `(completed_layers, total_layers)` after each layer (#3682).
            pub fn load_all_layers_with_progress(
                &self,
                on_layer_loaded: impl FnMut(usize, usize),
            ) -> Result<(), String> {
                self.runner
                    .borrow_mut()
                    .load_all_layers_with_progress(on_layer_loaded)
                    .map_err(|error| error.to_string())
            }

            /// Runs `MLComputePlan` for `layer_index` and returns
            /// `(operations_off_neural_engine, has_operation_on_gpu)`.
            pub fn verify_layer_placement(
                &self,
                layer_index: usize,
            ) -> Result<(usize, bool), String> {
                self.runner
                    .borrow_mut()
                    .verify_layer_placement(layer_index)
                    .map_err(|error| error.to_string())
            }
        }

        impl Drop for $struct_ty {
            fn drop(&mut self) {
                let _ = self.runner.borrow_mut().release_loaded_layers();
                self.state.cleanup_ephemeral_directory();
            }
        }
    };
}
pub(super) use delegate_sync_offload_lifecycle;

macro_rules! delegate_sync_offload_common_trait_methods {
    ($telemetry_ty:ty) => {
        fn tile_token_count(&self) -> usize {
            self.state.tile_token_count
        }

        fn is_fail_closed(&self) -> bool {
            self.state.fail_closed
        }

        fn release_loaded_layers(&self) -> usize {
            self.state.output_slab_pool.clear();
            self.runner.borrow_mut().release_loaded_layers()
        }

        fn clear_output_slab_pool(&self) {
            self.state.output_slab_pool.clear();
        }

        fn set_paused(&self, is_paused: bool) {
            self.state.is_paused.set(is_paused);
        }

        fn has_failed(&self) -> bool {
            self.state.has_failed.get()
        }

        fn telemetry_snapshot(&self) -> $telemetry_ty {
            self.state
                .telemetry_snapshot(self.runner.borrow().loaded_layer_count())
        }
    };
}
pub(super) use delegate_sync_offload_common_trait_methods;

/// Runs Qwen4 `Mixer OUT` (`4,096 -> 2,048`) tiles on `CpuAndNeuralEngine` while
/// the GPU rests idle, using pooled 16 KiB-aligned zero-copy output handoff,
/// two-slot ping-pong ANE tile pipelining, and bank-conflict-free Metal output
/// transposition.
#[derive(Debug)]
pub struct NeuralEngineMixerOutOffload {
    runner: RefCell<MixerOutRunner>,
    shape: MixerOutShape,
    state: SyncOffloadState,
}

impl NeuralEngineMixerOutOffload {
    /// Opens a compiled `mixer_out.mlmodelc` bundle on `CpuAndNeuralEngine`.
    pub fn open_compiled(
        runtime: &MlxRuntime,
        compiled_package_path: PathBuf,
        shape: MixerOutShape,
        layer_count: usize,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let runner = MixerOutRunner::open_ane(compiled_package_path, shape, layer_count)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            runner: RefCell::new(runner),
            shape,
            state: SyncOffloadState::new(
                runtime,
                shape.token_count,
                layer_count,
                is_pre_scaled_w8a8,
                fail_closed,
            ),
        })
    }

    fn run_fallback_projection_and_upload(
        &self,
        runtime: &MlxRuntime,
        layer_index: usize,
        input_slice: &[u16],
        tile_count: usize,
        token_peaks: Option<&MlxArray>,
        result_dtype: MlxDtype,
    ) -> Result<MlxArray, String> {
        let mut fallback = Vec::new();
        self.runner
            .borrow_mut()
            .project_layer_fp16_tiles(layer_index, input_slice, tile_count, &mut fallback)
            .map_err(|error| error.to_string())?;
        let fallback_token_major = upload_channel_major_tiles_as_token_major(
            runtime,
            &fallback,
            tile_count,
            self.shape.output_channels,
            self.shape.token_count,
            result_dtype,
        )
        .map_err(|error| error.to_string())?;
        let Some(peaks) = token_peaks else {
            return Ok(fallback_token_major);
        };
        let total_tokens = (tile_count * self.shape.token_count) as i32;
        let peaks_3d = runtime
            .reshape(peaks, &[1, total_tokens, 1])
            .map_err(|error| error.to_string())?;
        let scaled = runtime
            .multiply(
                &runtime
                    .astype(&fallback_token_major, MlxDtype::Float32)
                    .map_err(|error| error.to_string())?,
                &peaks_3d,
            )
            .map_err(|error| error.to_string())?;
        runtime
            .astype(&scaled, result_dtype)
            .map_err(|error| error.to_string())
    }
}

delegate_sync_offload_lifecycle!(NeuralEngineMixerOutOffload);

impl MixerOutEngine for NeuralEngineMixerOutOffload {
    delegate_sync_offload_common_trait_methods!(MixerOutOffloadTelemetry);

    fn handles(&self, token_count: i32) -> bool {
        self.state.can_accept_tokens(token_count)
    }

    fn project_mixer_out_tiles(
        &self,
        runtime: &MlxRuntime,
        request: MixerOutTileRequest<'_>,
    ) -> Result<MlxArray, String> {
        run_sync_tiled_ane_projection(
            SyncTiledProjectionContext {
                runtime,
                state: &self.state,
                shape: self.shape,
                layer_index: request.layer_index,
                tile_count: request.tile_count,
                is_channel_major_fp16: request.is_channel_major_fp16,
                result_dtype: request.result_dtype,
            },
            &self.runner,
            request.input,
            Some(|input_slice: &[u16], token_peaks: Option<&MlxArray>| {
                self.run_fallback_projection_and_upload(
                    runtime,
                    request.layer_index,
                    input_slice,
                    request.tile_count,
                    token_peaks,
                    request.result_dtype,
                )
            }),
        )
    }
}

/// Shared execution parameters for synchronous GPU -> ANE -> GPU tiled
/// projection handoffs (`Mixer OUT` and `Attention-IN`).
pub(crate) struct SyncTiledProjectionContext<'a> {
    pub(crate) runtime: &'a MlxRuntime,
    pub(crate) state: &'a SyncOffloadState,
    pub(crate) shape: MixerOutShape,
    pub(crate) layer_index: usize,
    pub(crate) tile_count: usize,
    pub(crate) is_channel_major_fp16: bool,
    pub(crate) result_dtype: MlxDtype,
}

/// Executes one synchronous tiled GPU -> ANE -> GPU handoff with pooled zero-copy
/// output slabs, Metal channel/token transpose kernels, and counter accounting.
pub(crate) fn run_sync_tiled_ane_projection<Runner, FallbackFn>(
    context: SyncTiledProjectionContext<'_>,
    runner: &RefCell<Runner>,
    input: &MlxArray,
    fallback_on_mlx_wrap_error: Option<FallbackFn>,
) -> Result<MlxArray, String>
where
    Runner: TiledFp16LayerRunner,
    FallbackFn: FnOnce(&[u16], Option<&MlxArray>) -> Result<MlxArray, String>,
{
    let handoff_started = Instant::now();
    let kernels = context.state.output_transpose_kernels.as_ref();
    let (prepared_tiles, token_peaks) = prepare_channel_major_tiles_and_peaks(
        context.runtime,
        kernels,
        input,
        context.shape.token_count,
        context.is_channel_major_fp16,
        context.state.is_pre_scaled_w8a8,
    )?;
    let gpu_eval_us =
        evaluate_prepared_tiles_and_peaks(context.runtime, &prepared_tiles, token_peaks.as_ref())?;
    let input_slice = evaluated_fp16_tile_slice(
        &prepared_tiles,
        context.tile_count,
        context.shape.input_channels,
        context.shape.token_count,
    )
    .map_err(|error| error.to_string())?;
    let output_elements = context
        .tile_count
        .saturating_mul(context.shape.output_channels)
        .saturating_mul(context.shape.token_count);
    let mut output_slab = context.state.output_slab_pool.checkout(output_elements);
    let timings = match runner
        .borrow_mut()
        .run_tiled_fp16(TiledFp16Run {
            layer_index: context.layer_index,
            input_tiles_fp16: input_slice,
            tile_count: context.tile_count,
            output_tiles_fp16: output_slab.as_mut_slice(),
        })
        .map_err(|error| error.to_string())
    {
        Ok(timings) => timings,
        Err(error) => {
            context.state.has_failed.set(true);
            return Err(error);
        }
    };
    let output_shape = [
        context.tile_count as i32,
        context.shape.output_channels as i32,
        context.shape.token_count as i32,
    ];
    let uploaded = match output_slab.into_mlx_array(&output_shape) {
        Ok(channel_major_fp16) => convert_channel_major_tiles_to_token_major(
            context.runtime,
            kernels,
            &channel_major_fp16,
            token_peaks.as_ref(),
            context.shape.output_channels,
            context.tile_count,
            context.shape.token_count,
            context.result_dtype,
        )?,
        Err(error) => match fallback_on_mlx_wrap_error {
            Some(fallback) => fallback(input_slice, token_peaks.as_ref())?,
            None => return Err(error.to_string()),
        },
    };
    let total_handoff_us = u64::try_from(handoff_started.elapsed().as_micros()).unwrap_or(u64::MAX);
    context.state.counters.record_invocation(
        context.tile_count * context.shape.token_count,
        gpu_eval_us,
        timings,
        total_handoff_us,
    );
    Ok(uploaded)
}

/// Evaluates prepared channel-major input tiles (and optional `PreScaledW8A8`
/// token peaks) on Metal and returns the wait duration in microseconds.
pub(crate) fn evaluate_prepared_tiles_and_peaks(
    runtime: &MlxRuntime,
    prepared_tiles: &MlxArray,
    token_peaks: Option<&MlxArray>,
) -> Result<u64, String> {
    let gpu_eval_started = Instant::now();
    match token_peaks {
        Some(peaks) => runtime
            .evaluate_arrays(&[prepared_tiles, peaks])
            .map_err(|error| error.to_string())?,
        None => runtime
            .evaluate_arrays(&[prepared_tiles])
            .map_err(|error| error.to_string())?,
    }
    Ok(u64::try_from(gpu_eval_started.elapsed().as_micros()).unwrap_or(u64::MAX))
}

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
        channel_major_tiles_fp16(runtime, input, tile_width as i32)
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
    if let Some(kernels) = kernels
        && let Some(transposed) = kernels
            .try_channel_major_tiles_to_token_major(
                runtime,
                channel_major_fp16,
                token_peaks,
                result_dtype,
            )
            .map_err(|error| error.to_string())?
    {
        return Ok(transposed);
    }
    let tokens_first = runtime
        .transpose_axes(channel_major_fp16, &[0, 2, 1])
        .map_err(|error| error.to_string())?;
    let total_tokens = (tile_count * tile_width) as i32;
    let reshaped = runtime
        .reshape(&tokens_first, &[1, total_tokens, output_channels as i32])
        .map_err(|error| error.to_string())?;
    let scaled = match token_peaks {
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
    if scaled.dtype() == result_dtype {
        return Ok(scaled);
    }
    runtime
        .astype(&scaled, result_dtype)
        .map_err(|error| error.to_string())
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
