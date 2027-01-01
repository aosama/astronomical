//! Apple Neural Engine implementations of [`AttentionInEngine`] (issue #3662):
//! - [`NeuralEngineAttentionInOffload`]: full 40-layer heterogeneous
//!   `Attention-IN` Thermal Offload (`2,048 -> 12,352` GDN + `2,048 -> 9,216`
//!   Full-Attn) backed by [`AttentionInRunner`].
//! - [`NeuralEngineAttnGateOverlap`]: concurrent 30-layer GDN `in_proj_z`
//!   (`2,048 -> 4,096`) overlap backed by [`AsyncOverlapCore`] running behind
//!   GPU `[qkv; b; a]` + `Conv1d` + WY chunkwise DeltaNet (`CB2`).

use std::cell::RefCell;
use std::path::PathBuf;

use mlx_bridge::MlxArray;
use neural_engine::core_ml::CoreMlComputeUnits;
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
    AneOverlapTileRequest, AttentionInEngine, AttentionInTelemetry, FullAttentionInRequest,
    PreparedLinearOutputGateTiles,
};

/// Runs Qwen4's full heterogeneous `Attention-IN` (`12,352` on GDN layers,
/// `9,216` on Full-Attn layers) on `CpuAndNeuralEngine` for deep Thermal Offload.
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
        let runner = AttentionInRunner::open(
            compiled_package_path,
            input_channels,
            tile_token_count,
            layer_output_channels,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .map_err(|error| error.to_string())?;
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
/// background thread across the 30 GDN layers while the GPU executes
/// `[qkv; b; a]` + `Conv1d` + WY chunkwise DeltaNet concurrently (`CB2`).
#[derive(Debug)]
pub struct NeuralEngineAttnGateOverlap {
    core: AsyncOverlapCore,
    /// Maps global decoder `layer_index` -> packed GDN function index `0..30`
    /// (`None` for full-attention layers, keeping loaded ANE handles at `30`).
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
    ) -> Option<crate::qwen3_5_core::model::attention::attention_in_engine::AneTileEmissionSpec>
    {
        self.handles_async_linear_output_gate(layer_index, token_count)
            .then(|| {
                crate::qwen3_5_core::model::attention::attention_in_engine::AneTileEmissionSpec {
                    tile_token_count: self.core.tile_token_count(),
                    compute_unit_scale: self.core.is_pre_scaled_w8a8(),
                }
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
