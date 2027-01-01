//! Concurrent Apple Neural Engine `Shared Expert` overlap implementation
//! backed by a compiled 40-layer multifunction FP16 `shared_expert.mlmodelc`
//! package and a persistent [`AsyncTileRunner`] worker thread, plus the shared
//! [`AsyncOverlapCore`] machinery reused by concurrent GDN `in_proj_z` overlap
//! (issue #3662).

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::decoder_run::async_tile_runner::{AsyncTileRunner, PendingAsyncTileJob};
use neural_engine::decoder_run::mixer_out_runner::MixerOutRunner;
use neural_engine::documents::mixer_out::MixerOutShape;
use neural_engine::page_aligned_fp16_pool::{CheckedOutFp16Slab, PageAlignedFp16Pool};
use runtime_integration::MlxRuntime;

use super::neural_engine_mixer_out_offload::{
    convert_channel_major_tiles_to_token_major, evaluate_prepared_tiles_and_peaks,
    offloaded_prompt_tokens_from_layer_tokens, prepare_channel_major_tiles_and_peaks,
};
use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    AneOverlapTileRequest, AnePrefillEngineTelemetry, PendingAneOverlapOutput,
    PrePreparedAneInputTiles, PreparedAneOverlapTiles,
};
use crate::qwen3_5_core::model::attention::shared_expert_engine::{
    PreparedSharedExpertTiles, SharedExpertOverlapEngine, SharedExpertOverlapTelemetry,
};
use crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels;

#[derive(Debug, Default)]
struct AsyncOverlapCounters {
    has_failed: AtomicBool,
    offloaded_layer_invocations: AtomicU64,
    offloaded_layer_tokens: AtomicU64,
    total_cb1_wait_microseconds: AtomicU64,
    total_write_input_microseconds: AtomicU64,
    total_ane_predict_microseconds: AtomicU64,
    total_read_output_microseconds: AtomicU64,
    total_join_wait_microseconds: AtomicU64,
    total_handoff_microseconds: AtomicU64,
}

/// Shared concurrent CB1 -> background ANE worker -> CB2 overlap engine core
/// used by both `Shared Expert` FP16 (`40L`) and GDN `in_proj_z` (`30L`).
#[derive(Debug)]
pub(crate) struct AsyncOverlapCore {
    async_runner: Arc<AsyncTileRunner>,
    output_slab_pool: Arc<PageAlignedFp16Pool>,
    output_transpose_kernels: Option<Rc<MixerOutChannelMajorKernels>>,
    shape: MixerOutShape,
    layer_count: usize,
    is_pre_scaled_w8a8: bool,
    ephemeral_compile_directory: Option<PathBuf>,
    is_paused: AtomicBool,
    vision_in_flight_count: Arc<AtomicUsize>,
    fail_closed: bool,
    counters: Arc<AsyncOverlapCounters>,
}

impl AsyncOverlapCore {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_compiled(
        runtime: &MlxRuntime,
        compiled_package_path: PathBuf,
        shape: MixerOutShape,
        layer_count: usize,
        thread_name: &str,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let runner = MixerOutRunner::open_ane(compiled_package_path, shape, layer_count)
            .map_err(|error| error.to_string())?;
        Self::from_runner(
            runtime,
            runner,
            thread_name,
            is_pre_scaled_w8a8,
            fail_closed,
        )
    }

    /// Wraps an already-opened (optionally pre-warmed) [`MixerOutRunner`] onto
    /// a dedicated background [`AsyncTileRunner`] thread (#3691).
    pub(crate) fn from_runner(
        runtime: &MlxRuntime,
        runner: MixerOutRunner,
        thread_name: &str,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let shape = runner.shape();
        let layer_count = runner.layer_count();
        let async_runner =
            AsyncTileRunner::spawn(runner, thread_name).map_err(|error| error.to_string())?;
        let output_transpose_kernels = MixerOutChannelMajorKernels::declare(runtime)
            .ok()
            .map(Rc::new);
        Ok(Self {
            async_runner: Arc::new(async_runner),
            output_slab_pool: PageAlignedFp16Pool::new(),
            output_transpose_kernels,
            shape,
            layer_count,
            is_pre_scaled_w8a8,
            ephemeral_compile_directory: None,
            is_paused: AtomicBool::new(false),
            vision_in_flight_count: Arc::new(AtomicUsize::new(0)),
            fail_closed,
            counters: Arc::new(AsyncOverlapCounters::default()),
        })
    }

    pub(crate) fn set_ephemeral_compile_directory(&mut self, directory: Option<PathBuf>) {
        self.ephemeral_compile_directory = directory;
    }

    pub(crate) fn set_vision_in_flight_counter(&mut self, counter: Arc<AtomicUsize>) {
        self.vision_in_flight_count = counter;
    }

    pub(crate) fn load_all_layers(&self) -> Result<(), String> {
        self.async_runner
            .load_all_layers()
            .map_err(|error| error.to_string())
    }

    pub(crate) fn load_all_layers_with_progress(
        &self,
        on_layer_loaded: impl FnMut(usize, usize),
    ) -> Result<(), String> {
        self.async_runner
            .load_all_layers_with_progress(on_layer_loaded)
            .map_err(|error| error.to_string())
    }

    pub(crate) fn verify_layer_placement(
        &self,
        slot_index: usize,
    ) -> Result<(usize, bool), String> {
        self.async_runner
            .verify_layer_placement(slot_index)
            .map_err(|error| error.to_string())
    }

    pub(crate) fn tile_token_count(&self) -> usize {
        self.shape.token_count
    }

    pub(crate) fn is_fail_closed(&self) -> bool {
        self.fail_closed
    }

    pub(crate) fn can_accept_tokens(&self, token_count: i32) -> bool {
        !self.counters.has_failed.load(Ordering::Relaxed)
            && !self.is_paused.load(Ordering::Relaxed)
            && self.vision_in_flight_count.load(Ordering::Acquire) == 0
            && usize::try_from(token_count).is_ok_and(|tokens| tokens >= self.shape.token_count)
    }

    pub(crate) fn release_loaded_layers(&self) -> usize {
        self.output_slab_pool.clear();
        self.async_runner.release_loaded_layers()
    }

    pub(crate) fn clear_output_slab_pool(&self) {
        self.output_slab_pool.clear();
    }

    pub(crate) fn set_paused(&self, is_paused: bool) {
        self.is_paused.store(is_paused, Ordering::Relaxed);
    }

    pub(crate) fn is_pre_scaled_w8a8(&self) -> bool {
        self.is_pre_scaled_w8a8
    }

    pub(crate) fn has_failed(&self) -> bool {
        self.counters.has_failed.load(Ordering::Relaxed)
    }

    /// Formats `hidden_states` into channel-major fp16 tiles (+ optional
    /// `PreScaledW8A8` per-token peaks) and flushes `CB1` via `async_eval`
    /// before the caller enqueues concurrent GPU work (`CB2`). When
    /// `pre_prepared_tiles` already matches this engine's tile width and
    /// scaling mode (#3688), skips the standalone Metal transpose dispatch.
    pub(crate) fn prepare_and_flush_cb1(
        &self,
        runtime: &MlxRuntime,
        slot_index: usize,
        hidden_states: &MlxArray,
        tile_count: usize,
        pre_prepared_tiles: Option<&PrePreparedAneInputTiles>,
    ) -> Result<PreparedAsyncOverlap, String> {
        let handoff_started = Instant::now();
        let (prepared_tiles, token_peaks) = if let Some(pre) = pre_prepared_tiles
            && pre.tile_count == tile_count
            && pre.tile_token_count == self.shape.token_count
            && pre.compute_unit_scale == self.is_pre_scaled_w8a8
            && pre.token_peaks.is_some() == self.is_pre_scaled_w8a8
        {
            let retained_tiles = pre
                .channel_major_fp16
                .retain()
                .map_err(|error| error.to_string())?;
            let retained_peaks = pre
                .token_peaks
                .as_ref()
                .map(|peaks| peaks.retain().map_err(|error| error.to_string()))
                .transpose()?;
            (retained_tiles, retained_peaks)
        } else {
            prepare_channel_major_tiles_and_peaks(
                runtime,
                self.output_transpose_kernels.as_deref(),
                hidden_states,
                self.shape.token_count,
                false,
                self.is_pre_scaled_w8a8,
            )?
        };
        match token_peaks.as_ref() {
            Some(peaks) => runtime
                .async_eval_arrays(&[&prepared_tiles, peaks])
                .map_err(|error| error.to_string())?,
            None => runtime
                .async_eval_arrays(&[&prepared_tiles])
                .map_err(|error| error.to_string())?,
        }
        Ok(PreparedAsyncOverlap {
            async_runner: Arc::clone(&self.async_runner),
            output_slab_pool: Arc::clone(&self.output_slab_pool),
            output_transpose_kernels: self.output_transpose_kernels.clone(),
            counters: Arc::clone(&self.counters),
            shape: self.shape,
            slot_index,
            tile_count,
            prepared_tiles,
            token_peaks,
            handoff_started,
        })
    }

    pub(crate) fn telemetry_snapshot(&self) -> AnePrefillEngineTelemetry {
        let cb1_wait = self
            .counters
            .total_cb1_wait_microseconds
            .load(Ordering::Relaxed);
        AnePrefillEngineTelemetry {
            tile_token_count: self.shape.token_count,
            layer_count: self.layer_count,
            loaded_layer_count: self.async_runner.loaded_layer_count(),
            offloaded_layer_invocations: self
                .counters
                .offloaded_layer_invocations
                .load(Ordering::Relaxed),
            offloaded_tokens: offloaded_prompt_tokens_from_layer_tokens(
                self.counters.offloaded_layer_tokens.load(Ordering::Relaxed),
                self.layer_count,
            ),
            total_gpu_eval_microseconds: cb1_wait,
            total_cb1_wait_microseconds: cb1_wait,
            total_write_input_microseconds: self
                .counters
                .total_write_input_microseconds
                .load(Ordering::Relaxed),
            total_ane_predict_microseconds: self
                .counters
                .total_ane_predict_microseconds
                .load(Ordering::Relaxed),
            total_read_output_microseconds: self
                .counters
                .total_read_output_microseconds
                .load(Ordering::Relaxed),
            total_join_wait_microseconds: self
                .counters
                .total_join_wait_microseconds
                .load(Ordering::Relaxed),
            total_handoff_microseconds: self
                .counters
                .total_handoff_microseconds
                .load(Ordering::Relaxed),
        }
    }
}

impl Drop for AsyncOverlapCore {
    fn drop(&mut self) {
        self.output_slab_pool.clear();
        let _ = self.async_runner.release_loaded_layers();
        if let Some(ephemeral_dir) = self.ephemeral_compile_directory.take() {
            let _ = std::fs::remove_dir_all(ephemeral_dir);
        }
    }
}

pub(crate) struct PreparedAsyncOverlap {
    async_runner: Arc<AsyncTileRunner>,
    output_slab_pool: Arc<PageAlignedFp16Pool>,
    output_transpose_kernels: Option<Rc<MixerOutChannelMajorKernels>>,
    counters: Arc<AsyncOverlapCounters>,
    shape: MixerOutShape,
    slot_index: usize,
    tile_count: usize,
    prepared_tiles: MlxArray,
    token_peaks: Option<MlxArray>,
    handoff_started: Instant,
}

impl PreparedAsyncOverlap {
    pub(crate) fn dispatch_after_gpu_enqueue(
        self,
        runtime: &MlxRuntime,
    ) -> Result<PendingAsyncOverlap, String> {
        let cb1_wait_us = evaluate_prepared_tiles_and_peaks(
            runtime,
            &self.prepared_tiles,
            self.token_peaks.as_ref(),
        )?;
        self.counters
            .total_cb1_wait_microseconds
            .fetch_add(cb1_wait_us, Ordering::Relaxed);
        let output_elements = self
            .tile_count
            .saturating_mul(self.shape.output_channels)
            .saturating_mul(self.shape.token_count);
        let output_slab = self.output_slab_pool.checkout(output_elements);
        let pending = self
            .async_runner
            .submit_evaluated_mlx_tiles(
                self.slot_index,
                self.prepared_tiles,
                self.shape.input_channels,
                self.shape.token_count,
                self.tile_count,
                output_slab,
            )
            .map_err(|error| {
                self.counters.has_failed.store(true, Ordering::Relaxed);
                error.to_string()
            })?;
        Ok(PendingAsyncOverlap {
            pending,
            output_transpose_kernels: self.output_transpose_kernels,
            counters: self.counters,
            shape: self.shape,
            tile_count: self.tile_count,
            token_peaks: self.token_peaks,
            handoff_started: self.handoff_started,
        })
    }
}

pub(crate) struct PendingAsyncOverlap {
    pending: PendingAsyncTileJob<MlxArray, CheckedOutFp16Slab>,
    output_transpose_kernels: Option<Rc<MixerOutChannelMajorKernels>>,
    counters: Arc<AsyncOverlapCounters>,
    shape: MixerOutShape,
    tile_count: usize,
    token_peaks: Option<MlxArray>,
    handoff_started: Instant,
}

impl PendingAsyncOverlap {
    pub(crate) fn join_output(
        self,
        runtime: &MlxRuntime,
        result_dtype: MlxDtype,
    ) -> Result<MlxArray, String> {
        let join_started = Instant::now();
        let (output_slab, timings) = self.pending.wait().map_err(|error| {
            self.counters.has_failed.store(true, Ordering::Relaxed);
            error.to_string()
        })?;
        let join_wait_us = u64::try_from(join_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        let output_shape = [
            self.tile_count as i32,
            self.shape.output_channels as i32,
            self.shape.token_count as i32,
        ];
        let channel_major_fp16 = output_slab
            .into_mlx_array(&output_shape)
            .map_err(|error| error.to_string())?;
        let token_major = convert_channel_major_tiles_to_token_major(
            runtime,
            self.output_transpose_kernels.as_deref(),
            &channel_major_fp16,
            self.token_peaks.as_ref(),
            self.shape.output_channels,
            self.tile_count,
            self.shape.token_count,
            result_dtype,
        )?;
        let total_handoff_us =
            u64::try_from(self.handoff_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.counters
            .offloaded_layer_invocations
            .fetch_add(1, Ordering::Relaxed);
        self.counters.offloaded_layer_tokens.fetch_add(
            (self.tile_count * self.shape.token_count) as u64,
            Ordering::Relaxed,
        );
        self.counters
            .total_write_input_microseconds
            .fetch_add(timings.write_input_microseconds, Ordering::Relaxed);
        self.counters
            .total_ane_predict_microseconds
            .fetch_add(timings.predict_microseconds, Ordering::Relaxed);
        self.counters
            .total_read_output_microseconds
            .fetch_add(timings.read_output_microseconds, Ordering::Relaxed);
        self.counters
            .total_join_wait_microseconds
            .fetch_add(join_wait_us, Ordering::Relaxed);
        self.counters
            .total_handoff_microseconds
            .fetch_add(total_handoff_us, Ordering::Relaxed);
        Ok(token_major)
    }
}

macro_rules! delegate_async_overlap_lifecycle {
    ($struct_ty:ty, $verify_method:ident) => {
        crate::qwen3_5_core::neural_engine::neural_engine_mixer_out_offload::delegate_ane_ephemeral_and_vision_builders!($struct_ty, core);

        impl $struct_ty {
            pub fn load_all_layers(&self) -> Result<(), String> {
                self.core.load_all_layers()
            }

            pub fn load_all_layers_with_progress(
                &self,
                on_layer_loaded: impl FnMut(usize, usize),
            ) -> Result<(), String> {
                self.core.load_all_layers_with_progress(on_layer_loaded)
            }

            pub fn $verify_method(&self, slot_index: usize) -> Result<(usize, bool), String> {
                self.core.verify_layer_placement(slot_index)
            }
        }
    };
}
pub(super) use delegate_async_overlap_lifecycle;

macro_rules! delegate_async_overlap_common_trait_methods {
    ($telemetry_ty:ty) => {
        fn tile_token_count(&self) -> usize {
            self.core.tile_token_count()
        }

        fn is_fail_closed(&self) -> bool {
            self.core.is_fail_closed()
        }

        fn release_loaded_layers(&self) -> usize {
            self.core.release_loaded_layers()
        }

        fn clear_output_slab_pool(&self) {
            self.core.clear_output_slab_pool();
        }

        fn set_paused(&self, is_paused: bool) {
            self.core.set_paused(is_paused);
        }

        fn has_failed(&self) -> bool {
            self.core.has_failed()
        }

        fn telemetry_snapshot(&self) -> $telemetry_ty {
            self.core.telemetry_snapshot()
        }
    };
}
pub(super) use delegate_async_overlap_common_trait_methods;

/// Runs Qwen4's gated `Shared Expert` (`2,048 -> 512 -> 2,048` + scalar gate)
/// in FP16 on `CpuAndNeuralEngine` on a persistent background thread while the
/// GPU executes routed MoE experts concurrently (`CB2`).
#[derive(Debug)]
pub struct NeuralEngineSharedExpertOverlap {
    core: AsyncOverlapCore,
}

impl NeuralEngineSharedExpertOverlap {
    /// Opens a compiled `shared_expert.mlmodelc` bundle on `CpuAndNeuralEngine`
    /// and spawns its persistent background worker thread.
    pub fn open_compiled(
        runtime: &MlxRuntime,
        compiled_package_path: PathBuf,
        hidden_channels: usize,
        tile_token_count: usize,
        layer_count: usize,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let shape = MixerOutShape::new(hidden_channels, hidden_channels, tile_token_count);
        let core = AsyncOverlapCore::open_compiled(
            runtime,
            compiled_package_path,
            shape,
            layer_count,
            "ane-shared-expert",
            false,
            fail_closed,
        )?;
        Ok(Self { core })
    }

    /// Wraps a pre-opened (and optionally warm-loaded) `shared_expert.mlmodelc`
    /// [`MixerOutRunner`] onto its background worker thread (#3691).
    pub fn from_runner(
        runtime: &MlxRuntime,
        runner: MixerOutRunner,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let core = AsyncOverlapCore::from_runner(
            runtime,
            runner,
            "ane-shared-expert",
            false,
            fail_closed,
        )?;
        Ok(Self { core })
    }
}

delegate_async_overlap_lifecycle!(NeuralEngineSharedExpertOverlap, verify_layer_placement);

impl SharedExpertOverlapEngine for NeuralEngineSharedExpertOverlap {
    delegate_async_overlap_common_trait_methods!(SharedExpertOverlapTelemetry);

    fn handles(&self, token_count: i32) -> bool {
        self.core.can_accept_tokens(token_count)
    }

    fn prepare_and_flush_cb1(
        &self,
        request: AneOverlapTileRequest<'_>,
    ) -> Result<Box<dyn PreparedSharedExpertTiles>, String> {
        Ok(Box::new(self.core.prepare_and_flush_cb1(
            request.runtime,
            request.layer_index,
            request.hidden_states,
            request.tile_count,
            request.pre_prepared_tiles,
        )?))
    }
}

impl PreparedAneOverlapTiles for PreparedAsyncOverlap {
    fn dispatch_after_gpu_enqueue(
        self: Box<Self>,
        runtime: &MlxRuntime,
    ) -> Result<Box<dyn PendingAneOverlapOutput>, String> {
        Ok(Box::new((*self).dispatch_after_gpu_enqueue(runtime)?))
    }
}

impl PendingAneOverlapOutput for PendingAsyncOverlap {
    fn join_output(
        self: Box<Self>,
        runtime: &MlxRuntime,
        result_dtype: MlxDtype,
    ) -> Result<MlxArray, String> {
        (*self).join_output(runtime, result_dtype)
    }
}
