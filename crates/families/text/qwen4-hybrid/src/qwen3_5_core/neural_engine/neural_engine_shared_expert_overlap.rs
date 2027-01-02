//! Concurrent Apple Neural Engine `Shared Expert` overlap implementation
//! backed by a compiled 40-layer multifunction FP16 `shared_expert.mlmodelc`
//! package and a persistent [`AsyncTileRunner`] worker thread, plus the shared
//! [`AsyncOverlapCore`] machinery reused by concurrent GDN `in_proj_z` and
//! pipelined full `Attention-IN` overlap (issue #3662).

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use mlx_bridge::MlxArray;
use neural_engine::decoder_run::async_tile_runner::{AneExecutionTicketQueue, AsyncTileRunner};
use neural_engine::decoder_run::mixer_out_runner::{MixerOutRunner, TiledFp16LayerRunner};
use neural_engine::documents::mixer_out::MixerOutShape;
use neural_engine::page_aligned_fp16_pool::PageAlignedFp16Pool;
use runtime_integration::MlxRuntime;

pub(crate) use super::ane_async_overlap_jobs::PreparedAsyncOverlap;
use super::neural_engine_mixer_out_offload::{
    offloaded_prompt_tokens_from_layer_tokens, prepare_channel_major_tiles_and_peaks,
};
use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    AneOverlapTileRequest, AnePrefillEngineTelemetry, PrePreparedAneInputTiles,
};
use crate::qwen3_5_core::model::attention::shared_expert_engine::{
    PreparedSharedExpertTiles, SharedExpertOverlapEngine, SharedExpertOverlapTelemetry,
};
use crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels;

#[derive(Debug, Default)]
pub(super) struct AsyncOverlapCounters {
    pub(super) has_failed: AtomicBool,
    pub(super) offloaded_layer_invocations: AtomicU64,
    pub(super) offloaded_layer_tokens: AtomicU64,
    pub(super) total_cb1_wait_microseconds: AtomicU64,
    pub(super) total_write_input_microseconds: AtomicU64,
    pub(super) total_ane_predict_microseconds: AtomicU64,
    pub(super) total_read_output_microseconds: AtomicU64,
    pub(super) total_join_wait_microseconds: AtomicU64,
    pub(super) total_handoff_microseconds: AtomicU64,
}

/// Shared concurrent CB1 -> background ANE worker -> CB2 overlap engine core
/// used by `Shared Expert` FP16 (`40L`), `in_proj_z` (`30–40L`), and
/// heterogeneous `Attention-IN` (`40L` `12,352` / `9,216`).
#[derive(Debug)]
pub(crate) struct AsyncOverlapCore<R: TiledFp16LayerRunner + Send + 'static = MixerOutRunner> {
    async_runner: Arc<AsyncTileRunner<R>>,
    output_slab_pool: Arc<PageAlignedFp16Pool>,
    output_transpose_kernels: Option<Rc<MixerOutChannelMajorKernels>>,
    input_channels: usize,
    tile_token_count: usize,
    output_channels_by_slot: Arc<[usize]>,
    is_pre_scaled_w8a8: bool,
    ephemeral_compile_directory: Option<PathBuf>,
    is_paused: AtomicBool,
    vision_in_flight_count: Arc<AtomicUsize>,
    fail_closed: bool,
    counters: Arc<AsyncOverlapCounters>,
}

impl AsyncOverlapCore<MixerOutRunner> {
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
        Self::from_runner_with_ticket_queue(
            runtime,
            runner,
            thread_name,
            is_pre_scaled_w8a8,
            fail_closed,
            None,
        )
    }

    pub(crate) fn from_runner_with_ticket_queue(
        runtime: &MlxRuntime,
        runner: MixerOutRunner,
        thread_name: &str,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
        ticket_queue: Option<Arc<AneExecutionTicketQueue>>,
    ) -> Result<Self, String> {
        let shape = runner.shape();
        let layer_count = runner.layer_count();
        Self::from_heterogeneous_runner_with_ticket_queue(
            runtime,
            runner,
            shape.input_channels,
            shape.token_count,
            vec![shape.output_channels; layer_count],
            thread_name,
            is_pre_scaled_w8a8,
            fail_closed,
            ticket_queue,
        )
    }
}

impl<R: TiledFp16LayerRunner + Send + 'static> AsyncOverlapCore<R> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_heterogeneous_runner_with_ticket_queue(
        runtime: &MlxRuntime,
        runner: R,
        input_channels: usize,
        tile_token_count: usize,
        output_channels_by_slot: Vec<usize>,
        thread_name: &str,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
        ticket_queue: Option<Arc<AneExecutionTicketQueue>>,
    ) -> Result<Self, String> {
        let async_runner =
            AsyncTileRunner::spawn_with_ticket_queue(runner, thread_name, ticket_queue)
                .map_err(|error| error.to_string())?;
        let output_transpose_kernels = MixerOutChannelMajorKernels::declare(runtime)
            .ok()
            .map(Rc::new);
        Ok(Self {
            async_runner: Arc::new(async_runner),
            output_slab_pool: PageAlignedFp16Pool::new(),
            output_transpose_kernels,
            input_channels,
            tile_token_count,
            output_channels_by_slot: output_channels_by_slot.into(),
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
        self.tile_token_count
    }

    pub(crate) fn layer_count(&self) -> usize {
        self.output_channels_by_slot.len()
    }

    pub(crate) fn slot_output_channels(&self, slot_index: usize) -> Option<usize> {
        self.output_channels_by_slot.get(slot_index).copied()
    }

    pub(crate) fn is_fail_closed(&self) -> bool {
        self.fail_closed
    }

    pub(crate) fn can_accept_tokens(&self, token_count: i32) -> bool {
        let minimum_tokens = (self.tile_token_count / 2).max(32);
        !self.counters.has_failed.load(Ordering::Relaxed)
            && !self.is_paused.load(Ordering::Relaxed)
            && self.vision_in_flight_count.load(Ordering::Acquire) == 0
            && usize::try_from(token_count).is_ok_and(|tokens| tokens >= minimum_tokens)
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

    pub(crate) fn prepare_and_flush_cb1(
        &self,
        runtime: &MlxRuntime,
        slot_index: usize,
        hidden_states: &MlxArray,
        tile_count: usize,
        pre_prepared_tiles: Option<&PrePreparedAneInputTiles>,
    ) -> Result<PreparedAsyncOverlap<R>, String> {
        self.prepare_tiles(
            runtime,
            slot_index,
            hidden_states,
            tile_count,
            pre_prepared_tiles,
            true,
        )
    }

    /// Formats `hidden_states` into channel-major fp16 tiles (+ optional
    /// `PreScaledW8A8` per-token peaks) and optionally flushes `CB1` via
    /// `async_eval`. Reuses `pre_prepared_tiles` directly whenever `pre.tile_count >= tile_count`
    /// (`#3688`), enabling zero-copy Roofline Token-Split prefix dispatches.
    pub(crate) fn prepare_tiles(
        &self,
        runtime: &MlxRuntime,
        slot_index: usize,
        hidden_states: &MlxArray,
        tile_count: usize,
        pre_prepared_tiles: Option<&PrePreparedAneInputTiles>,
        should_flush_cb1: bool,
    ) -> Result<PreparedAsyncOverlap<R>, String> {
        let handoff_started = Instant::now();
        let output_channels = self
            .slot_output_channels(slot_index)
            .ok_or_else(|| format!("ANE slot {slot_index} out of bounds"))?;
        let shape = MixerOutShape::new(self.input_channels, output_channels, self.tile_token_count);
        let padded_tokens = tile_count.saturating_mul(self.tile_token_count);
        let valid_token_count = hidden_states
            .shape()
            .get(1)
            .and_then(|&tokens| usize::try_from(tokens).ok())
            .filter(|&tokens| tokens > 0 && tokens <= padded_tokens)
            .unwrap_or(padded_tokens);
        let (prepared_tiles, token_peaks) = if let Some(pre) = pre_prepared_tiles
            && pre.tile_count >= tile_count
            && pre.tile_token_count == self.tile_token_count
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
                self.tile_token_count,
                false,
                self.is_pre_scaled_w8a8,
            )?
        };
        if should_flush_cb1 {
            match token_peaks.as_ref() {
                Some(peaks) => runtime
                    .async_eval_arrays(&[&prepared_tiles, peaks])
                    .map_err(|error| error.to_string())?,
                None => runtime
                    .async_eval_arrays(&[&prepared_tiles])
                    .map_err(|error| error.to_string())?,
            }
        }
        Ok(PreparedAsyncOverlap {
            async_runner: Arc::clone(&self.async_runner),
            output_slab_pool: Arc::clone(&self.output_slab_pool),
            output_transpose_kernels: self.output_transpose_kernels.clone(),
            counters: Arc::clone(&self.counters),
            shape,
            slot_index,
            tile_count,
            valid_token_count,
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
        let layer_count = self.layer_count();
        AnePrefillEngineTelemetry {
            tile_token_count: self.tile_token_count,
            layer_count,
            loaded_layer_count: self.async_runner.loaded_layer_count(),
            offloaded_layer_invocations: self
                .counters
                .offloaded_layer_invocations
                .load(Ordering::Relaxed),
            offloaded_tokens: offloaded_prompt_tokens_from_layer_tokens(
                self.counters.offloaded_layer_tokens.load(Ordering::Relaxed),
                layer_count,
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

impl<R: TiledFp16LayerRunner + Send + 'static> Drop for AsyncOverlapCore<R> {
    fn drop(&mut self) {
        self.output_slab_pool.clear();
        let _ = self.async_runner.release_loaded_layers();
        if let Some(ephemeral_dir) = self.ephemeral_compile_directory.take() {
            let _ = std::fs::remove_dir_all(ephemeral_dir);
        }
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
        Self::from_runner_with_ticket_queue(runtime, runner, fail_closed, None)
    }

    pub fn from_runner_with_ticket_queue(
        runtime: &MlxRuntime,
        runner: MixerOutRunner,
        fail_closed: bool,
        ticket_queue: Option<Arc<AneExecutionTicketQueue>>,
    ) -> Result<Self, String> {
        let core = AsyncOverlapCore::from_runner_with_ticket_queue(
            runtime,
            runner,
            "ane-shared-expert",
            false,
            fail_closed,
            ticket_queue,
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
        self.prepare_tiles(request, true)
    }

    fn prepare_tiles(
        &self,
        request: AneOverlapTileRequest<'_>,
        should_flush_cb1: bool,
    ) -> Result<Box<dyn PreparedSharedExpertTiles>, String> {
        Ok(Box::new(
            self.core.prepare_request_tiles(request, should_flush_cb1)?,
        ))
    }
}

impl<R: TiledFp16LayerRunner + Send + 'static> AsyncOverlapCore<R> {
    pub(crate) fn prepare_request_tiles(
        &self,
        request: AneOverlapTileRequest<'_>,
        should_flush_cb1: bool,
    ) -> Result<PreparedAsyncOverlap<R>, String> {
        self.prepare_tiles(
            request.runtime,
            request.layer_index,
            request.hidden_states,
            request.tile_count,
            request.pre_prepared_tiles,
            should_flush_cb1,
        )
    }
}
