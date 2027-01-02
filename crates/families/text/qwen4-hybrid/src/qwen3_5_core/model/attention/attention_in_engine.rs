//! Hardware-agnostic seam for Apple Neural Engine `Attention-IN` execution
//! during Qwen4 prompt prefill (issue #3662), supporting two mutually exclusive
//! strategies:
//! - **Full `Attention-IN` Thermal Offload:** runs the full `2,048 -> 12,352`
//!   (GDN, `[qkv; b; a; z]`) and `2,048 -> 9,216` (Full-Attn, `[q; k; v]`)
//!   projections on ANE across all 40 layers while the GPU rests idle.
//! - **Concurrent `in_proj_z` Overlap:** runs GDN's `2,048 -> 4,096` output
//!   gate projection asynchronously on ANE across the 30 GDN layers while the
//!   GPU runs the contiguous `[qkv; b; a]` slice, `Conv1d`, and WY chunkwise
//!   DeltaNet recurrence (`CB2`) at 100% GPU utilization.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::mixer_out_engine::AnePrefillEngineTelemetry;
pub use super::mixer_out_engine::{
    AneOverlapTileRequest, AneTileEmissionSpec, PendingAneOverlapOutput as PendingLinearOutputGate,
    PrePreparedAneInputTiles, PreparedAneOverlapTiles as PreparedLinearOutputGateTiles,
};

/// Live session telemetry for ANE `Attention-IN` or async `in_proj_z` execution.
pub type AttentionInTelemetry = AnePrefillEngineTelemetry;

/// Parameters for one synchronous full `Attention-IN` projection on ANE.
pub struct FullAttentionInRequest<'a> {
    pub runtime: &'a MlxRuntime,
    pub layer_index: usize,
    pub hidden_states: &'a MlxArray,
    pub tile_count: usize,
    pub expected_output_channels: usize,
    pub result_dtype: MlxDtype,
}

/// Parameters for preparing one asynchronous concurrent or lookahead full
/// `Attention-IN` (`12,352` on GDN, `9,216` on Full-Attn) ANE tile batch.
pub struct FullAttentionInOverlapRequest<'a> {
    pub runtime: &'a MlxRuntime,
    pub layer_index: usize,
    pub hidden_states: &'a MlxArray,
    pub tile_count: usize,
    pub expected_output_channels: usize,
    pub pre_prepared_tiles: Option<&'a PrePreparedAneInputTiles>,
    pub should_flush_cb1: bool,
}

/// Hardware-agnostic seam for ANE `Attention-IN` (Thermal Offload and
/// Pipelined Concurrent Overlap) and concurrent `in_proj_z` execution.
pub trait AttentionInEngine: std::fmt::Debug {
    /// Fixed spatial tile width (`512`) compiled into the ANE package.
    fn tile_token_count(&self) -> usize;

    /// Whether failures abort the forward pass (parity contracts) instead of
    /// falling back to the GPU (live serving).
    fn is_fail_closed(&self) -> bool;

    /// Whether this engine offloads the full `Attention-IN` projection
    /// (`12,352` on GDN or `9,216` on Full-Attn) synchronously for `(layer_index, token_count)`.
    fn handles_full_attention_in(&self, layer_index: usize, token_count: i32) -> bool {
        let _ = (layer_index, token_count);
        false
    }

    /// Projects `request.tile_count` tiles through full `Attention-IN` on ANE,
    /// returning lazy token-major `[1, tile_count * tile_token_count,
    /// expected_output_channels]` in `result_dtype`.
    fn project_full_attention_in(
        &self,
        request: FullAttentionInRequest<'_>,
    ) -> Result<MlxArray, String> {
        let _ = request;
        Err("full Attention-IN offload is not supported by this engine".to_owned())
    }

    /// Whether this engine overlaps full `Attention-IN` (`12,352` on GDN or
    /// `9,216` on Full-Attn) asynchronously via Cross-Span Lookahead and
    /// Intra-Span Roofline Token-Split for `(layer_index, token_count)`.
    fn handles_async_full_attention_in(&self, layer_index: usize, token_count: i32) -> bool {
        let _ = (layer_index, token_count);
        false
    }

    /// Returns tile emission geometry when `lane_mixing_read` can emit
    /// channel-major FP16 tiles (and optional `PreScaledW8A8` per-token peaks)
    /// directly for asynchronous full `Attention-IN` overlap.
    fn async_full_attention_in_tile_emission_spec(
        &self,
        _layer_index: usize,
        _token_count: i32,
    ) -> Option<AneTileEmissionSpec> {
        None
    }

    /// Chooses how many leading `tile_token_count` tiles of a `token_count`
    /// span should run on ANE concurrently with GPU tail projection when the
    /// span was not already pre-computed via Cross-Span Lookahead.
    fn roofline_split_ane_tile_count(&self, _layer_index: usize, _token_count: i32) -> usize {
        0
    }

    /// Prepares channel-major FP16 tiles (and optional `PreScaledW8A8` peaks)
    /// for asynchronous full `Attention-IN` execution on ANE.
    fn prepare_async_full_attention_in(
        &self,
        request: FullAttentionInOverlapRequest<'_>,
    ) -> Result<Box<dyn PreparedLinearOutputGateTiles>, String> {
        let _ = request;
        Err("asynchronous full Attention-IN overlap is not supported by this engine".to_owned())
    }

    /// Whether this engine overlaps GDN `in_proj_z` (`2,048 -> 4,096`)
    /// concurrently on ANE for `(layer_index, token_count)`.
    fn handles_async_linear_output_gate(&self, layer_index: usize, token_count: i32) -> bool {
        let _ = (layer_index, token_count);
        false
    }

    /// Returns tile emission geometry when the caller can fuse channel-major
    /// FP16 tile generation (and optional `PreScaledW8A8` peak extraction) into
    /// `lane_mixing_read` (#3688).
    fn async_linear_gate_tile_emission_spec(
        &self,
        _layer_index: usize,
        _token_count: i32,
    ) -> Option<AneTileEmissionSpec> {
        None
    }

    /// Prepares channel-major fp16 tiles (and optional `PreScaledW8A8` peaks)
    /// for `request.hidden_states` and flushes them in `CB1`.
    fn prepare_linear_gate_cb1(
        &self,
        request: AneOverlapTileRequest<'_>,
    ) -> Result<Box<dyn PreparedLinearOutputGateTiles>, String> {
        let _ = request;
        Err("concurrent linear output-gate overlap is not supported by this engine".to_owned())
    }

    /// Releases resident Core ML layer handles immediately.
    fn release_loaded_layers(&self) -> usize;

    /// Releases idle pooled `PageAlignedFp16Pool` output slabs without unloading
    /// compiled Core ML layer handles (Tier 1 memory reclamation, #3002).
    fn clear_output_slab_pool(&self) {}

    /// Pauses or resumes execution on one loaded model for A-B-A benchmarks.
    fn set_paused(&self, is_paused: bool);

    /// Whether an unrecoverable ANE execution error disabled this engine.
    fn has_failed(&self) -> bool;

    /// Snapshot of cumulative invocations and timings since model load.
    fn telemetry_snapshot(&self) -> AttentionInTelemetry;
}

/// Computes `(tile_count, offloaded_tokens, leading_prefix_tensor)` for one
/// `[1, tokens, channels]` activation given an ANE `tile_token_count` (exact
/// floor tiles).
pub fn slice_ane_tiled_prefix(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    tile_token_count: usize,
) -> Result<Option<(usize, i32, MlxArray)>, TextExecutionError> {
    let shape = hidden_states.shape();
    let tile_width = i32::try_from(tile_token_count).unwrap_or(0);
    if shape.len() != 3 || shape[0] != 1 || tile_width <= 0 || shape[1] < tile_width {
        return Ok(None);
    }
    let tile_count = (shape[1] / tile_width) as usize;
    let offloaded_tokens = (tile_count as i32) * tile_width;
    let ane_input = slice_leading_tokens(runtime, hidden_states, offloaded_tokens)?;
    Ok(Some((tile_count, offloaded_tokens, ane_input)))
}

/// Computes `(ceil_tile_count, valid_token_count, retained_input)` for token-wise
/// `1x1 conv` ANE projections (`Shared Expert` and Lookahead `Attention-IN`),
/// zero-padding any partial trailing tile inside the fused Metal transpose
/// kernels so 100% of tokens run on ANE without GPU tail matmuls or `concat`.
pub fn slice_or_pad_ane_tiles(
    hidden_states: &MlxArray,
    tile_token_count: usize,
) -> Result<Option<(usize, i32, MlxArray)>, TextExecutionError> {
    let shape = hidden_states.shape();
    let tile_width = i32::try_from(tile_token_count).unwrap_or(0);
    let minimum_tokens = (tile_width / 2).max(32);
    if shape.len() != 3 || shape[0] != 1 || tile_width <= 0 || shape[1] < minimum_tokens {
        return Ok(None);
    }
    let valid_tokens = shape[1];
    let tile_count = ((valid_tokens + tile_width - 1) / tile_width) as usize;
    Ok(Some((tile_count, valid_tokens, hidden_states.retain()?)))
}

pub(crate) fn slice_leading_tokens(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    leading_tokens: i32,
) -> Result<MlxArray, TextExecutionError> {
    let shape = hidden_states.shape();
    if leading_tokens == shape[1] {
        return Ok(hidden_states.retain()?);
    }
    Ok(runtime.slice(
        hidden_states,
        &[0, 0, 0],
        &[shape[0], leading_tokens, shape[2]],
        &[1, 1, 1],
    )?)
}

pub fn slice_trailing_tokens(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    start_token: i32,
    total_tokens: i32,
) -> Result<MlxArray, TextExecutionError> {
    let shape = hidden_states.shape();
    Ok(runtime.slice(
        hidden_states,
        &[0, start_token, 0],
        &[shape[0], total_tokens, shape[2]],
        &[1, 1, 1],
    )?)
}
