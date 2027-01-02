//! Hardware-agnostic seam for concurrent Apple Neural Engine `Shared Expert`
//! overlap during Qwen4 prompt prefill (issue #3662).
//!
//! Uses a two-phase zero-bubble protocol so the Metal GPU never stalls waiting
//! for ANE:
//! 1. [`SharedExpertOverlapEngine::prepare_and_flush_cb1`] prepares
//!    channel-major fp16 tiles from the normalized MoE input and flushes them in
//!    a tiny Metal command buffer (`CB1`).
//! 2. The caller immediately builds and flushes GPU routed MoE (`CB2`) right
//!    behind `CB1`, keeping Metal at 100% occupancy.
//! 3. [`PreparedSharedExpertTiles::dispatch_after_gpu_enqueue`] waits **only**
//!    for `CB1` and dispatches the tiles onto the background ANE worker thread
//!    while `CB2` executes routed MoE on the GPU.
//! 4. [`PendingSharedExpertOutput::join_output`] collects the gated shared
//!    expert output (`~3.4 ms` ANE vs `~14.1 ms` GPU routed MoE at `T = 4,096`)
//!    for lazy addition with the routed sum.

use super::mixer_out_engine::AnePrefillEngineTelemetry;
pub use super::mixer_out_engine::{
    AneOverlapTileRequest, AneTileEmissionSpec,
    PendingAneOverlapOutput as PendingSharedExpertOutput, PrePreparedAneInputTiles,
    PreparedAneOverlapTiles as PreparedSharedExpertTiles,
};

/// Live session telemetry for concurrent ANE `Shared Expert` overlap.
pub type SharedExpertOverlapTelemetry = AnePrefillEngineTelemetry;

/// Hardware-agnostic seam for executing Qwen4's gated `Shared Expert` MLP on
/// the Apple Neural Engine concurrently with GPU routed MoE during prefill.
pub trait SharedExpertOverlapEngine: std::fmt::Debug {
    /// Fixed spatial tile width (`512`) compiled into `shared_expert.mlpackage`.
    fn tile_token_count(&self) -> usize;

    /// Whether `token_count` has at least one full ANE tile and overlap is
    /// active, unpaused, and healthy.
    fn handles(&self, token_count: i32) -> bool;

    /// Returns tile emission geometry when the caller can fuse channel-major
    /// FP16 tile generation into `lane_mixing_read` (#3688).
    fn ane_tile_emission_spec(&self, token_count: i32) -> Option<AneTileEmissionSpec> {
        self.handles(token_count).then(|| AneTileEmissionSpec {
            tile_token_count: self.tile_token_count(),
            compute_unit_scale: false,
        })
    }

    /// Whether errors abort the forward pass (hardware parity contracts) or
    /// fall back gracefully to the GPU shared expert (live serving).
    fn is_fail_closed(&self) -> bool;

    /// Builds channel-major fp16 tiles for `request.hidden_states` (`[1,
    /// tile_count * tile_token_count, hidden_size]`) and flushes them in `CB1`.
    fn prepare_and_flush_cb1(
        &self,
        request: AneOverlapTileRequest<'_>,
    ) -> Result<Box<dyn PreparedSharedExpertTiles>, String>;

    /// Like [`Self::prepare_and_flush_cb1`], skipping the immediate `async_eval`
    /// flush when `should_flush_cb1` is `false` so callers co-scheduling
    /// lookahead `Attention-IN` can evaluate both tile sets in a single barrier.
    fn prepare_tiles(
        &self,
        request: AneOverlapTileRequest<'_>,
        should_flush_cb1: bool,
    ) -> Result<Box<dyn PreparedSharedExpertTiles>, String> {
        let _ = should_flush_cb1;
        self.prepare_and_flush_cb1(request)
    }

    /// Releases resident Core ML layer handles immediately.
    fn release_loaded_layers(&self) -> usize;

    /// Releases idle pooled `PageAlignedFp16Pool` output slabs without unloading
    /// compiled Core ML layer handles (Tier 1 memory reclamation, #3002).
    fn clear_output_slab_pool(&self) {}

    /// Pauses or resumes overlap on one loaded model for A-B-A benchmarks.
    fn set_paused(&self, is_paused: bool);

    /// Whether an unrecoverable ANE execution error disabled overlap.
    fn has_failed(&self) -> bool;

    /// Snapshot of cumulative overlap counts and timings since model load.
    fn telemetry_snapshot(&self) -> SharedExpertOverlapTelemetry;
}
