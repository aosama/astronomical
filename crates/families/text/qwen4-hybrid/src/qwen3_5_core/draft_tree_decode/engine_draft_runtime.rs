//! Thin re-export of `text_generation::speculative::engine_draft_runtime` with
//! a `DraftRoundTarget` loader helper.

use std::path::Path;

pub use text_generation::speculative::engine_draft_runtime::{
    DraftRuntimeLoadOutcome as Qwen3_5DraftRuntimeLoadOutcome,
    SpeculativeDraftLoadingError as Qwen3_5SpeculativeDraftLoadingError,
    SpeculativeDraftRuntime as Qwen3_5SpeculativeDraftRuntime,
};

use super::draft_round_target::{DraftRoundTarget, QwenDraftRoundModel};
use crate::qwen3_5_core::PerformanceAttribution;

/// Finds and loads the paired DFlash drafter for a `DraftRoundTarget`.
pub fn load_for_target<Target: DraftRoundTarget>(
    model: &mut Target,
    active_memory_limit_bytes: usize,
    target_model_directory: &Path,
    performance_attribution: &mut PerformanceAttribution,
) -> Result<Qwen3_5DraftRuntimeLoadOutcome, Qwen3_5SpeculativeDraftLoadingError> {
    let mut adapter = QwenDraftRoundModel::Exclusive(model);
    Qwen3_5SpeculativeDraftRuntime::load_for_model(
        &mut adapter,
        active_memory_limit_bytes,
        target_model_directory,
        performance_attribution,
    )
}
