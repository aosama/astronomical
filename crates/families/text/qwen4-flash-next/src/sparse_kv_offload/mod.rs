//! Offloaded sparse `astro_decoder_state_cache` session and prefill-tail
//! warm-up for Qwen4 / Flash-Next (Design 2, issue #3076).

mod block_packing;
mod model_integration;
mod rewind_and_lookahead;
mod session;
pub mod superblock_lookahead_replay;
mod warmup;

#[cfg(test)]
mod tests;

pub use model_integration::{SparseKvOffloadSessionOptions, SparseKvOffloadTransitionSummary};
pub use session::{
    HydratedPagedSdpaInputs, OffloadedSparseKvConfig, OffloadedSparseKvSession,
    OffloadedSparseKvSessionMetrics, StepTailWindow,
};
pub use superblock_lookahead_replay::{
    LayerSuperblockTrace, SuperblockLookaheadReplayConfig, SuperblockLookaheadReplayVerdict,
    evaluate_superblock_lookahead_replay,
};
pub use warmup::{PREFILL_TAIL_WARMUP_WINDOW_TOKENS, PrefillTailWarmupTracker};
