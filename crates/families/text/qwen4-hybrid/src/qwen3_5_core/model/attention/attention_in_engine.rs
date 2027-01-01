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

use super::mixer_out_engine::AnePrefillEngineTelemetry;
pub use super::mixer_out_engine::{
    AneOverlapTileRequest, PendingAneOverlapOutput as PendingLinearOutputGate,
    PreparedAneOverlapTiles as PreparedLinearOutputGateTiles,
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

/// Hardware-agnostic seam for ANE `Attention-IN` (Thermal Offload) and
/// concurrent `in_proj_z` (Concurrent Overlap) execution.
pub trait AttentionInEngine: std::fmt::Debug {
    /// Fixed spatial tile width (`512`) compiled into the ANE package.
    fn tile_token_count(&self) -> usize;

    /// Whether failures abort the forward pass (parity contracts) instead of
    /// falling back to the GPU (live serving).
    fn is_fail_closed(&self) -> bool;

    /// Whether this engine offloads the full `Attention-IN` projection
    /// (`12,352` on GDN or `9,216` on Full-Attn) for `(layer_index, token_count)`.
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

    /// Whether this engine overlaps GDN `in_proj_z` (`2,048 -> 4,096`)
    /// concurrently on ANE for `(layer_index, token_count)`.
    fn handles_async_linear_output_gate(&self, layer_index: usize, token_count: i32) -> bool {
        let _ = (layer_index, token_count);
        false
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
