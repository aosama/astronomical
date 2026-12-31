//! Apple Neural Engine Thermal Offload implementation of [`MixerOutEngine`]
//! backed by a compiled multifunction `mixer_out.mlmodelc` package (issue #3661).

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::mixer_out_runner::MixerOutRunner;
use neural_engine::documents::mixer_out::MixerOutShape;
use neural_engine::mlx_hand_off::{
    channel_major_tiles_fp16, evaluated_fp16_tile_slice, upload_channel_major_tiles_as_token_major,
};
use neural_engine::page_aligned_fp16_pool::PageAlignedFp16Pool;
use runtime_integration::MlxRuntime;

use crate::model::attention::mixer_out_engine::{
    MixerOutEngine, MixerOutOffloadTelemetry, MixerOutTileRequest,
};
use crate::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels;

/// Runs Qwen4 `Mixer OUT` (`4,096 -> 2,048`) tiles on `CpuAndNeuralEngine` while
/// the GPU rests idle, using pooled 16 KiB-aligned zero-copy output handoff,
/// two-slot ping-pong ANE tile pipelining, and bank-conflict-free Metal output
/// transposition.
#[derive(Debug)]
pub struct NeuralEngineMixerOutOffload {
    runner: RefCell<MixerOutRunner>,
    output_slab_pool: Arc<PageAlignedFp16Pool>,
    output_transpose_kernels: Option<MixerOutChannelMajorKernels>,
    shape: MixerOutShape,
    layer_count: usize,
    is_pre_scaled_w8a8: bool,
    ephemeral_compile_directory: Option<PathBuf>,
    is_paused: Cell<bool>,
    has_failed: Cell<bool>,
    fail_closed: bool,
    offloaded_layer_invocations: Cell<u64>,
    /// Cumulative tokens summed across individual layer calls; divided by
    /// `layer_count` when snapshotted so status reports prompt tokens once.
    offloaded_layer_tokens: Cell<u64>,
    total_gpu_eval_microseconds: Cell<u64>,
    total_write_input_microseconds: Cell<u64>,
    total_ane_predict_microseconds: Cell<u64>,
    total_read_output_microseconds: Cell<u64>,
    total_handoff_microseconds: Cell<u64>,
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
        let runner = MixerOutRunner::open(
            compiled_package_path,
            shape,
            layer_count,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .map_err(|error| error.to_string())?;
        let output_transpose_kernels = MixerOutChannelMajorKernels::declare(runtime).ok();
        Ok(Self {
            runner: RefCell::new(runner),
            output_slab_pool: PageAlignedFp16Pool::new(),
            output_transpose_kernels,
            shape,
            layer_count,
            is_pre_scaled_w8a8,
            ephemeral_compile_directory: None,
            is_paused: Cell::new(false),
            has_failed: Cell::new(false),
            fail_closed,
            offloaded_layer_invocations: Cell::new(0),
            offloaded_layer_tokens: Cell::new(0),
            total_gpu_eval_microseconds: Cell::new(0),
            total_write_input_microseconds: Cell::new(0),
            total_ane_predict_microseconds: Cell::new(0),
            total_read_output_microseconds: Cell::new(0),
            total_handoff_microseconds: Cell::new(0),
        })
    }

    /// Attaches an ephemeral compile directory to be removed when dropped.
    pub fn with_ephemeral_compile_directory(mut self, directory: Option<PathBuf>) -> Self {
        self.ephemeral_compile_directory = directory;
        self
    }

    /// Eagerly loads all `layer_count` multifunction entry points up front.
    pub fn load_all_layers(&self) -> Result<(), String> {
        self.runner
            .borrow_mut()
            .load_all_layers()
            .map_err(|error| error.to_string())
    }

    /// Runs `MLComputePlan` for `layer_index` and returns
    /// `(operations_off_neural_engine, has_operation_on_gpu)`.
    pub fn verify_layer_placement(&self, layer_index: usize) -> Result<(usize, bool), String> {
        self.runner
            .borrow_mut()
            .verify_layer_placement(layer_index)
            .map_err(|error| error.to_string())
    }

    fn prepare_channel_major_and_optional_peaks(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        is_channel_major_fp16: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), String> {
        let base_tiles = if is_channel_major_fp16 {
            input.retain().map_err(|error| error.to_string())?
        } else {
            channel_major_tiles_fp16(runtime, input, self.shape.token_count as i32)
                .map_err(|error| error.to_string())?
        };
        if !self.is_pre_scaled_w8a8 {
            return Ok((base_tiles, None));
        }
        if let Some(kernels) = self.output_transpose_kernels.as_ref()
            && let Some((unit_scaled, token_peaks)) = kernels
                .try_channel_major_fp16_unit_scale(runtime, &base_tiles)
                .map_err(|error| error.to_string())?
        {
            return Ok((unit_scaled, Some(token_peaks)));
        }
        normalize_tiles_unit_peak_mlx(runtime, &base_tiles)
    }

    fn convert_channel_major_output_to_token_major(
        &self,
        runtime: &MlxRuntime,
        channel_major_fp16: &MlxArray,
        token_peaks: Option<&MlxArray>,
        tile_count: usize,
        result_dtype: MlxDtype,
    ) -> Result<MlxArray, String> {
        if let Some(kernels) = self.output_transpose_kernels.as_ref()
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
        let total_tokens = (tile_count * self.shape.token_count) as i32;
        let reshaped = runtime
            .reshape(
                &tokens_first,
                &[1, total_tokens, self.shape.output_channels as i32],
            )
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

    fn evaluate_prepared_tiles(
        &self,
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

    fn record_invocation_timings(
        &self,
        tile_count: usize,
        gpu_eval_us: u64,
        timings: neural_engine::decoder_run::mixer_out_runner::MixerOutTileTimings,
        total_handoff_us: u64,
    ) {
        self.offloaded_layer_invocations
            .set(self.offloaded_layer_invocations.get().saturating_add(1));
        self.offloaded_layer_tokens.set(
            self.offloaded_layer_tokens
                .get()
                .saturating_add((tile_count * self.shape.token_count) as u64),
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

impl Drop for NeuralEngineMixerOutOffload {
    fn drop(&mut self) {
        self.output_slab_pool.clear();
        let _ = self.runner.borrow_mut().release_loaded_layers();
        if let Some(ephemeral_dir) = self.ephemeral_compile_directory.take() {
            let _ = std::fs::remove_dir_all(ephemeral_dir);
        }
    }
}

impl MixerOutEngine for NeuralEngineMixerOutOffload {
    fn tile_token_count(&self) -> usize {
        self.shape.token_count
    }

    fn handles(&self, token_count: i32) -> bool {
        !self.has_failed.get()
            && !self.is_paused.get()
            && usize::try_from(token_count).is_ok_and(|tokens| tokens >= self.shape.token_count)
    }

    fn is_fail_closed(&self) -> bool {
        self.fail_closed
    }

    fn project_mixer_out_tiles(
        &self,
        runtime: &MlxRuntime,
        request: MixerOutTileRequest<'_>,
    ) -> Result<MlxArray, String> {
        let handoff_started = Instant::now();
        let (prepared_tiles, token_peaks) = self.prepare_channel_major_and_optional_peaks(
            runtime,
            request.input,
            request.is_channel_major_fp16,
        )?;
        let gpu_eval_us =
            self.evaluate_prepared_tiles(runtime, &prepared_tiles, token_peaks.as_ref())?;
        let input_slice = evaluated_fp16_tile_slice(
            &prepared_tiles,
            request.tile_count,
            self.shape.input_channels,
            self.shape.token_count,
        )
        .map_err(|error| error.to_string())?;

        let output_elements = request
            .tile_count
            .saturating_mul(self.shape.output_channels)
            .saturating_mul(self.shape.token_count);
        let mut output_slab = self.output_slab_pool.checkout(output_elements);
        let timings = match self.runner.borrow_mut().project_layer_fp16_tiles_into(
            request.layer_index,
            input_slice,
            request.tile_count,
            output_slab.as_mut_slice(),
        ) {
            Ok(timings) => timings,
            Err(error) => {
                self.has_failed.set(true);
                return Err(error.to_string());
            }
        };

        let output_shape = [
            request.tile_count as i32,
            self.shape.output_channels as i32,
            self.shape.token_count as i32,
        ];
        let uploaded = match output_slab.into_mlx_array(&output_shape) {
            Ok(channel_major_fp16) => self.convert_channel_major_output_to_token_major(
                runtime,
                &channel_major_fp16,
                token_peaks.as_ref(),
                request.tile_count,
                request.result_dtype,
            )?,
            Err(_) => self.run_fallback_projection_and_upload(
                runtime,
                request.layer_index,
                input_slice,
                request.tile_count,
                token_peaks.as_ref(),
                request.result_dtype,
            )?,
        };

        let total_handoff_us =
            u64::try_from(handoff_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.record_invocation_timings(request.tile_count, gpu_eval_us, timings, total_handoff_us);
        Ok(uploaded)
    }

    fn release_loaded_layers(&self) -> usize {
        self.output_slab_pool.clear();
        self.runner.borrow_mut().release_loaded_layers()
    }

    fn set_paused(&self, is_paused: bool) {
        self.is_paused.set(is_paused);
    }

    fn has_failed(&self) -> bool {
        self.has_failed.get()
    }

    fn telemetry_snapshot(&self) -> MixerOutOffloadTelemetry {
        MixerOutOffloadTelemetry {
            tile_token_count: self.shape.token_count,
            layer_count: self.layer_count,
            loaded_layer_count: self.runner.borrow().loaded_layer_count(),
            offloaded_layer_invocations: self.offloaded_layer_invocations.get(),
            // Divide summed per-layer tile tokens by `layer_count` so callers
            // report prompt tokens offloaded once rather than 40× layer-tokens.
            offloaded_tokens: offloaded_prompt_tokens_from_layer_tokens(
                self.offloaded_layer_tokens.get(),
                self.layer_count,
            ),
            total_gpu_eval_microseconds: self.total_gpu_eval_microseconds.get(),
            total_write_input_microseconds: self.total_write_input_microseconds.get(),
            total_ane_predict_microseconds: self.total_ane_predict_microseconds.get(),
            total_read_output_microseconds: self.total_read_output_microseconds.get(),
            total_handoff_microseconds: self.total_handoff_microseconds.get(),
        }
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
