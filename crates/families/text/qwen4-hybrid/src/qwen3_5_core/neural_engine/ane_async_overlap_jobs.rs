//! Prepared and in-flight asynchronous ANE tile overlap job handles shared by
//! `NeuralEngineSharedExpertOverlap`, `NeuralEngineOutputGatePrefill`, and
//! `NeuralEngineAttentionInOffload`.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxDtype};
use neural_engine::decoder_run::async_tile_runner::{AsyncTileRunner, PendingAsyncTileJob};
use neural_engine::decoder_run::mixer_out_runner::{MixerOutRunner, TiledFp16LayerRunner};
use neural_engine::documents::mixer_out::MixerOutShape;
use neural_engine::page_aligned_fp16_pool::{CheckedOutFp16Slab, PageAlignedFp16Pool};
use runtime_integration::MlxRuntime;

use super::ane_tile_conversion::convert_channel_major_tiles_to_token_major_for_valid_tokens;
use super::neural_engine_mixer_out_offload::evaluate_prepared_tiles_and_peaks;
use super::neural_engine_shared_expert_overlap::AsyncOverlapCounters;
use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    PendingAneOverlapOutput, PreparedAneOverlapTiles,
};
use crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels;

pub(crate) struct PreparedAsyncOverlap<R: TiledFp16LayerRunner + Send + 'static = MixerOutRunner> {
    pub(super) async_runner: Arc<AsyncTileRunner<R>>,
    pub(super) output_slab_pool: Arc<PageAlignedFp16Pool>,
    pub(super) output_transpose_kernels: Option<Rc<MixerOutChannelMajorKernels>>,
    pub(super) counters: Arc<AsyncOverlapCounters>,
    pub(super) shape: MixerOutShape,
    pub(super) slot_index: usize,
    pub(super) tile_count: usize,
    pub(super) valid_token_count: usize,
    pub(super) prepared_tiles: MlxArray,
    pub(super) token_peaks: Option<MlxArray>,
    pub(super) handoff_started: Instant,
}

impl<R: TiledFp16LayerRunner + Send + 'static> PreparedAsyncOverlap<R> {
    pub(crate) fn append_evaluation_arrays<'a>(&'a self, arrays: &mut Vec<&'a MlxArray>) {
        arrays.push(&self.prepared_tiles);
        if let Some(peaks) = self.token_peaks.as_ref() {
            arrays.push(peaks);
        }
    }

    pub(crate) fn dispatch_evaluated_tiles(
        self,
        cb1_wait_us: u64,
    ) -> Result<PendingAsyncOverlap, String> {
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
            valid_token_count: self.valid_token_count,
            token_peaks: self.token_peaks,
            handoff_started: self.handoff_started,
        })
    }

    pub(crate) fn dispatch_after_gpu_enqueue(
        self,
        runtime: &MlxRuntime,
    ) -> Result<PendingAsyncOverlap, String> {
        let cb1_wait_us = evaluate_prepared_tiles_and_peaks(
            runtime,
            &self.prepared_tiles,
            self.token_peaks.as_ref(),
        )?;
        self.dispatch_evaluated_tiles(cb1_wait_us)
    }
}

pub(crate) struct PendingAsyncOverlap {
    pending: PendingAsyncTileJob<MlxArray, CheckedOutFp16Slab>,
    output_transpose_kernels: Option<Rc<MixerOutChannelMajorKernels>>,
    counters: Arc<AsyncOverlapCounters>,
    shape: MixerOutShape,
    tile_count: usize,
    valid_token_count: usize,
    token_peaks: Option<MlxArray>,
    handoff_started: Instant,
}

impl PendingAsyncOverlap {
    pub(crate) fn join_output(
        self,
        runtime: &MlxRuntime,
        result_dtype: MlxDtype,
    ) -> Result<MlxArray, String> {
        self.join_output_with_optional_residual(runtime, None, result_dtype)
    }

    pub(crate) fn join_output_with_optional_residual(
        self,
        runtime: &MlxRuntime,
        residual: Option<&MlxArray>,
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
        let token_major = convert_channel_major_tiles_to_token_major_for_valid_tokens(
            runtime,
            self.output_transpose_kernels.as_deref(),
            &channel_major_fp16,
            self.token_peaks.as_ref(),
            residual,
            self.shape.output_channels,
            self.tile_count,
            self.shape.token_count,
            self.valid_token_count,
            result_dtype,
        )?;
        let total_handoff_us =
            u64::try_from(self.handoff_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.counters
            .offloaded_layer_invocations
            .fetch_add(1, Ordering::Relaxed);
        self.counters
            .offloaded_layer_tokens
            .fetch_add(self.valid_token_count as u64, Ordering::Relaxed);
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

impl<R: TiledFp16LayerRunner + Send + 'static> PreparedAneOverlapTiles for PreparedAsyncOverlap<R> {
    fn append_evaluation_arrays<'a>(&'a self, arrays: &mut Vec<&'a MlxArray>) {
        Self::append_evaluation_arrays(self, arrays);
    }

    fn dispatch_evaluated_tiles(
        self: Box<Self>,
        cb1_wait_microseconds: u64,
    ) -> Result<Box<dyn PendingAneOverlapOutput>, String> {
        Ok(Box::new(
            (*self).dispatch_evaluated_tiles(cb1_wait_microseconds)?,
        ))
    }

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

    fn join_output_adding_residual(
        self: Box<Self>,
        runtime: &MlxRuntime,
        residual: &MlxArray,
        output_dtype: MlxDtype,
    ) -> Result<MlxArray, String> {
        (*self).join_output_with_optional_residual(runtime, Some(residual), output_dtype)
    }
}
