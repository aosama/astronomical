//! Apple Neural Engine implementations of [`AttentionInEngine`] (issue #3662):
//! - [`NeuralEngineAttentionInOverlap`]: pipelined asynchronous 40-layer
//!   heterogeneous `Attention-IN` (`2,048 -> 12,352` GDN + `2,048 -> 9,216`
//!   Full-Attn) backed by [`AsyncOverlapCore<AttentionInRunner>`], running
//!   Cross-Span + Cross-Layer `100%` Lookahead behind GPU `Routed MoE` and
//!   Intra-Span Roofline Token-Split on cold prologue spans.
//! - [`NeuralEngineAttentionInOffload`]: synchronous 40-layer heterogeneous
//!   `Attention-IN` Thermal Offload when no `Shared Expert` slice is paired.
//! - [`NeuralEngineAttnGateOverlap`]: concurrent `in_proj_z` (`2,048 -> 4,096`)
//!   overlap for legacy `v1.3/v1.4` checkpoints without `attn_in.mlpackage`.

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mlx_bridge::MlxArray;
use neural_engine::core_ml::CoreMlComputeUnits;
use neural_engine::decoder_run::async_tile_runner::AneExecutionTicketQueue;
use neural_engine::decoder_run::attention_in_runner::AttentionInRunner;
use neural_engine::decoder_run::mixer_out_runner::MixerOutRunner;
use neural_engine::documents::mixer_out::MixerOutShape;
use runtime_integration::MlxRuntime;

use super::neural_engine_mixer_out_offload::{
    SyncOffloadState, SyncTiledProjectionContext, delegate_sync_offload_common_trait_methods,
    delegate_sync_offload_lifecycle, run_sync_tiled_ane_projection,
};
use super::neural_engine_shared_expert_overlap::{
    AsyncOverlapCore, delegate_async_overlap_common_trait_methods, delegate_async_overlap_lifecycle,
};
use crate::qwen3_5_core::model::attention::attention_in_engine::{
    AneOverlapTileRequest, AneTileEmissionSpec, AttentionInEngine, AttentionInTelemetry,
    FullAttentionInOverlapRequest, FullAttentionInRequest, PreparedLinearOutputGateTiles,
};

/// Default Intra-Span Roofline Token-Split numerator (`0` for multi-tile spans):
/// real-hardware Phase 3 benchmarks (`4,096` tokens on M5 Pro) showed that
/// Intra-Span `50%` Token-Split regresses by `-6.9%` vs pure GPU because the
/// GPU tail still reads 100% of `Attention-IN` weights from DRAM and pays an
/// `8.1 GiB` `concatenate_axis` copy, whereas `100%` Cross-Span + Cross-Layer
/// Lookahead (`>= 2` spans) eliminates both and delivers `+19.4%+` speedup.
/// Exact single-tile spans (`total_tokens == tile_width`, e.g. `T = 512` parity
/// verification) still run `1` tile (`100%`) with zero `concatenate_axis`.
pub const DEFAULT_ROOFLINE_SPLIT_EIGHTHS: usize = 0;

/// Runs Qwen4's full heterogeneous `Attention-IN` (`12,352` on GDN layers,
/// `9,216` on Full-Attn layers) asynchronously on a persistent background ANE
/// thread coordinated with `Shared Expert` via [`AneExecutionTicketQueue`].
#[derive(Debug)]
pub struct NeuralEngineAttentionInOverlap {
    core: AsyncOverlapCore<AttentionInRunner>,
    roofline_split_eighths: AtomicUsize,
}

fn open_ane_attention_in_runner(
    compiled_package_path: PathBuf,
    input_channels: usize,
    tile_token_count: usize,
    layer_output_channels: Vec<usize>,
) -> Result<AttentionInRunner, String> {
    AttentionInRunner::open(
        compiled_package_path,
        input_channels,
        tile_token_count,
        layer_output_channels,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .map_err(|error| error.to_string())
}

impl NeuralEngineAttentionInOverlap {
    pub fn open_compiled(
        runtime: &MlxRuntime,
        compiled_package_path: PathBuf,
        input_channels: usize,
        tile_token_count: usize,
        layer_output_channels: Vec<usize>,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let runner = open_ane_attention_in_runner(
            compiled_package_path,
            input_channels,
            tile_token_count,
            layer_output_channels,
        )?;
        Self::from_runner_with_ticket_queue(runtime, runner, is_pre_scaled_w8a8, fail_closed, None)
    }

    pub fn from_runner_with_ticket_queue(
        runtime: &MlxRuntime,
        runner: AttentionInRunner,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
        ticket_queue: Option<Arc<AneExecutionTicketQueue>>,
    ) -> Result<Self, String> {
        let input_channels = runner.input_channels();
        let tile_token_count = runner.token_count();
        let layer_count = runner.layer_count();
        let output_channels_by_slot: Vec<usize> = (0..layer_count)
            .map(|idx| runner.layer_output_channels(idx).unwrap_or(0))
            .collect();
        let core = AsyncOverlapCore::from_heterogeneous_runner_with_ticket_queue(
            runtime,
            runner,
            input_channels,
            tile_token_count,
            output_channels_by_slot,
            "ane-attn-in-overlap",
            is_pre_scaled_w8a8,
            fail_closed,
            ticket_queue,
        )?;
        Ok(Self {
            core,
            roofline_split_eighths: AtomicUsize::new(DEFAULT_ROOFLINE_SPLIT_EIGHTHS),
        })
    }

    /// Updates the Intra-Span Roofline Token-Split numerator (`0..=8` eighths)
    /// without reloading ANE slots so profiler races can compare split ratios
    /// on one resident model (`0` disables multi-tile intra-span split).
    pub fn set_roofline_split_eighths(&self, eighths: usize) {
        self.roofline_split_eighths
            .store(eighths.min(8), Ordering::Relaxed);
    }
}

delegate_async_overlap_lifecycle!(NeuralEngineAttentionInOverlap, verify_layer_placement);

impl AttentionInEngine for NeuralEngineAttentionInOverlap {
    delegate_async_overlap_common_trait_methods!(AttentionInTelemetry);

    fn handles_async_full_attention_in(&self, layer_index: usize, token_count: i32) -> bool {
        layer_index < self.core.layer_count() && self.core.can_accept_tokens(token_count)
    }

    fn async_full_attention_in_tile_emission_spec(
        &self,
        layer_index: usize,
        token_count: i32,
    ) -> Option<AneTileEmissionSpec> {
        // `lane_mixing_read_ane_tiles` only runs at full 2D `[256, T/32, H/32]`
        // (8,192-threadgroup) occupancy when `compute_unit_scale == false` (FP16).
        // For `PreScaledW8A8`, `lane_mixing_read` (8,192 TGs, 0 barriers) paired
        // with `token_major_row_peaks` (512 TGs, 0 barriers) + 2D
        // `token_major_to_channel_major_fp16` (8,192 TGs, 1 barrier) avoids the
        // `grid_z = 1` 129-barrier `precise::exp` occupancy bottleneck.
        if self.core.is_pre_scaled_w8a8() {
            return None;
        }
        self.handles_async_full_attention_in(layer_index, token_count)
            .then(|| AneTileEmissionSpec {
                tile_token_count: self.core.tile_token_count(),
                compute_unit_scale: false,
            })
    }

    fn roofline_split_ane_tile_count(&self, layer_index: usize, token_count: i32) -> usize {
        if !self.handles_async_full_attention_in(layer_index, token_count) {
            return 0;
        }
        compute_roofline_split_tile_count(
            usize::try_from(token_count).unwrap_or(0),
            self.core.tile_token_count(),
            self.roofline_split_eighths.load(Ordering::Relaxed),
        )
    }

    fn prepare_async_full_attention_in(
        &self,
        request: FullAttentionInOverlapRequest<'_>,
    ) -> Result<Box<dyn PreparedLinearOutputGateTiles>, String> {
        let configured_output = self
            .core
            .slot_output_channels(request.layer_index)
            .ok_or_else(|| {
                format!(
                    "layer {} missing from async Attention-IN engine",
                    request.layer_index
                )
            })?;
        if configured_output != request.expected_output_channels {
            return Err(format!(
                "async Attention-IN layer {} output mismatch: engine={configured_output}, expected={}",
                request.layer_index, request.expected_output_channels
            ));
        }
        let tile_request =
            crate::qwen3_5_core::model::attention::mixer_out_engine::AneOverlapTileRequest {
                runtime: request.runtime,
                layer_index: request.layer_index,
                hidden_states: request.hidden_states,
                tile_count: request.tile_count,
                pre_prepared_tiles: request.pre_prepared_tiles,
            };
        Ok(Box::new(self.core.prepare_request_tiles(
            tile_request,
            request.should_flush_cb1,
        )?))
    }
}

/// Computes how many `tile_width` tiles run on ANE during Intra-Span Roofline
/// Token-Split (`split_eighths / 8` of `total_tokens`, rounded to the nearest
/// tile and clamped to `[1, total_tiles]`). A single exact tile (`total_tokens == tile_width`)
/// always runs 100% on ANE (`1` tile).
#[must_use]
pub fn compute_roofline_split_tile_count(
    total_tokens: usize,
    tile_width: usize,
    split_eighths: usize,
) -> usize {
    if tile_width == 0 || total_tokens < tile_width {
        return 0;
    }
    let total_tiles = total_tokens / tile_width;
    if total_tokens == tile_width {
        return total_tiles;
    }
    if split_eighths == 0 {
        return 0;
    }
    if split_eighths >= 8 {
        return total_tiles;
    }
    let clamped_eighths = split_eighths.clamp(1, 7);
    let target_ane_tokens = total_tokens
        .saturating_mul(clamped_eighths)
        .saturating_add(4 * tile_width)
        / 8;
    let rounded_tiles = target_ane_tokens / tile_width;
    // Leave at least one tile's worth of work (or remainder tail) for the GPU
    // whenever `total_tokens > tile_width` so both accelerators overlap.
    let max_parallel_tiles = if total_tokens.is_multiple_of(tile_width) {
        (total_tiles - 1).max(1)
    } else {
        total_tiles
    };
    rounded_tiles.clamp(1, max_parallel_tiles)
}

/// Runs Qwen4's full heterogeneous `Attention-IN` (`12,352` on GDN layers,
/// `9,216` on Full-Attn layers) synchronously on `CpuAndNeuralEngine` for
/// standalone Thermal Offload.
#[derive(Debug)]
pub struct NeuralEngineAttentionInOffload {
    runner: RefCell<AttentionInRunner>,
    input_channels: usize,
    state: SyncOffloadState,
}

impl NeuralEngineAttentionInOffload {
    pub fn open_compiled(
        runtime: &MlxRuntime,
        compiled_package_path: PathBuf,
        input_channels: usize,
        tile_token_count: usize,
        layer_output_channels: Vec<usize>,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let runner = open_ane_attention_in_runner(
            compiled_package_path,
            input_channels,
            tile_token_count,
            layer_output_channels,
        )?;
        Ok(Self::from_runner(
            runtime,
            runner,
            is_pre_scaled_w8a8,
            fail_closed,
        ))
    }

    /// Wraps a pre-opened (and optionally warm-loaded) [`AttentionInRunner`] (#3691).
    pub fn from_runner(
        runtime: &MlxRuntime,
        runner: AttentionInRunner,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Self {
        let input_channels = runner.input_channels();
        let tile_token_count = runner.token_count();
        let layer_count = runner.layer_count();
        Self {
            runner: RefCell::new(runner),
            input_channels,
            state: SyncOffloadState::new(
                runtime,
                tile_token_count,
                layer_count,
                is_pre_scaled_w8a8,
                fail_closed,
            ),
        }
    }
}

delegate_sync_offload_lifecycle!(NeuralEngineAttentionInOffload);

impl AttentionInEngine for NeuralEngineAttentionInOffload {
    delegate_sync_offload_common_trait_methods!(AttentionInTelemetry);

    fn handles_full_attention_in(&self, layer_index: usize, token_count: i32) -> bool {
        layer_index < self.state.layer_count && self.state.can_accept_tokens(token_count)
    }

    fn project_full_attention_in(
        &self,
        request: FullAttentionInRequest<'_>,
    ) -> Result<MlxArray, String> {
        let configured_output = self
            .runner
            .borrow()
            .layer_output_channels(request.layer_index)
            .ok_or_else(|| {
                format!(
                    "layer {} missing from Attention-IN runner",
                    request.layer_index
                )
            })?;
        if configured_output != request.expected_output_channels {
            return Err(format!(
                "Attention-IN layer {} output mismatch: runner={configured_output}, expected={}",
                request.layer_index, request.expected_output_channels
            ));
        }
        let shape = MixerOutShape::new(
            self.input_channels,
            request.expected_output_channels,
            self.state.tile_token_count,
        );
        run_sync_tiled_ane_projection(
            SyncTiledProjectionContext {
                runtime: request.runtime,
                state: &self.state,
                shape,
                layer_index: request.layer_index,
                tile_count: request.tile_count,
                is_channel_major_fp16: false,
                result_dtype: request.result_dtype,
            },
            &self.runner,
            request.hidden_states,
            None::<fn(&[u16], Option<&MlxArray>) -> Result<MlxArray, String>>,
        )
    }
}

/// Runs GDN `in_proj_z` (`2,048 -> 4,096`) asynchronously on a persistent ANE
/// background thread across the 30 GDN layers (or 40 layers with de-interleaved
/// `q_gate`) while the GPU executes `[qkv; b; a]` + `Conv1d` + WY chunkwise
/// DeltaNet concurrently (`CB2`).
#[derive(Debug)]
pub struct NeuralEngineAttnGateOverlap {
    core: AsyncOverlapCore,
    gdn_slot_by_decoder_layer: Vec<Option<usize>>,
}

impl NeuralEngineAttnGateOverlap {
    #[allow(clippy::too_many_arguments)]
    pub fn open_compiled(
        runtime: &MlxRuntime,
        compiled_package_path: PathBuf,
        input_channels: usize,
        output_channels: usize,
        tile_token_count: usize,
        gdn_slot_by_decoder_layer: Vec<Option<usize>>,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let gdn_layer_count = gdn_slot_by_decoder_layer
            .iter()
            .filter(|slot| slot.is_some())
            .count();
        let shape = MixerOutShape::new(input_channels, output_channels, tile_token_count);
        let core = AsyncOverlapCore::open_compiled(
            runtime,
            compiled_package_path,
            shape,
            gdn_layer_count,
            "ane-attn-gate",
            is_pre_scaled_w8a8,
            fail_closed,
        )?;
        Ok(Self {
            core,
            gdn_slot_by_decoder_layer,
        })
    }

    /// Wraps a pre-opened (and optionally warm-loaded) `in_proj_z.mlmodelc`
    /// [`MixerOutRunner`] onto its background worker thread (#3691).
    pub fn from_runner(
        runtime: &MlxRuntime,
        runner: MixerOutRunner,
        gdn_slot_by_decoder_layer: Vec<Option<usize>>,
        is_pre_scaled_w8a8: bool,
        fail_closed: bool,
    ) -> Result<Self, String> {
        let core = AsyncOverlapCore::from_runner(
            runtime,
            runner,
            "ane-attn-gate",
            is_pre_scaled_w8a8,
            fail_closed,
        )?;
        Ok(Self {
            core,
            gdn_slot_by_decoder_layer,
        })
    }
}

delegate_async_overlap_lifecycle!(NeuralEngineAttnGateOverlap, verify_gdn_slot_placement);

impl AttentionInEngine for NeuralEngineAttnGateOverlap {
    delegate_async_overlap_common_trait_methods!(AttentionInTelemetry);

    fn handles_async_linear_output_gate(&self, layer_index: usize, token_count: i32) -> bool {
        self.core.can_accept_tokens(token_count)
            && self
                .gdn_slot_by_decoder_layer
                .get(layer_index)
                .copied()
                .flatten()
                .is_some()
    }

    fn async_linear_gate_tile_emission_spec(
        &self,
        layer_index: usize,
        token_count: i32,
    ) -> Option<AneTileEmissionSpec> {
        if self.core.is_pre_scaled_w8a8() {
            return None;
        }
        self.handles_async_linear_output_gate(layer_index, token_count)
            .then(|| AneTileEmissionSpec {
                tile_token_count: self.core.tile_token_count(),
                compute_unit_scale: false,
            })
    }

    fn prepare_linear_gate_cb1(
        &self,
        request: AneOverlapTileRequest<'_>,
    ) -> Result<Box<dyn PreparedLinearOutputGateTiles>, String> {
        let gdn_slot = self
            .gdn_slot_by_decoder_layer
            .get(request.layer_index)
            .copied()
            .flatten()
            .ok_or_else(|| {
                format!(
                    "decoder layer {} has no GDN in_proj_z slot",
                    request.layer_index
                )
            })?;
        Ok(Box::new(self.core.prepare_and_flush_cb1(
            request.runtime,
            gdn_slot,
            request.hidden_states,
            request.tile_count,
            request.pre_prepared_tiles,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::compute_roofline_split_tile_count;

    #[test]
    fn should_compute_roofline_split_tile_counts_for_aligned_and_unaligned_spans() {
        // Negative / sub-tile boundaries return 0.
        assert_eq!(compute_roofline_split_tile_count(0, 512, 4), 0);
        assert_eq!(compute_roofline_split_tile_count(511, 512, 4), 0);
        assert_eq!(compute_roofline_split_tile_count(1024, 0, 4), 0);

        // Exact 1-tile boundary (T=512) runs 100% on ANE.
        assert_eq!(compute_roofline_split_tile_count(512, 512, 4), 1);

        // Standard multi-tile and unaligned spans at 4/8 (50%).
        assert_eq!(compute_roofline_split_tile_count(1024, 512, 4), 1);
        assert_eq!(compute_roofline_split_tile_count(2048, 512, 4), 2);
        assert_eq!(compute_roofline_split_tile_count(4001, 512, 4), 4);
        assert_eq!(compute_roofline_split_tile_count(4096, 512, 4), 4);

        // Higher ANE ratio (5/8) and full ANE offload (8/8).
        assert_eq!(compute_roofline_split_tile_count(4096, 512, 5), 5);
        assert_eq!(compute_roofline_split_tile_count(4096, 512, 8), 8);
    }
}
