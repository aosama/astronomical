//! Thin re-export and `DraftRoundTarget` wrapper over
//! `text_generation::speculative::draft_tree_round`.

use engine_core::speculative_decoding::dflash_drafter::DFlashDrafterConfiguration;
use text_generation::decoder_state::RequestDecoderStateStack;
use text_generation::execution_error::TextExecutionError;
pub use text_generation::speculative::draft_tree_round::{
    DraftRoundPolicyInput, DraftSession, DraftTreeRoundOutcome, DraftTreeRoundRequest,
    DraftTreeRoundStages, StageCost, context_position_matches_pending,
    pending_tap_span_is_contiguous, resolve_capture_tap_layer_ids, rows_beyond_the_context_limit,
};

use super::draft_round_target::{DraftRoundTarget, QwenDraftRoundModel};
use super::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime;
use crate::qwen3_5_core::configuration::Qwen3_5Config;

/// Resolves the target layer indices where draft hidden-state taps are captured
/// for `config` and `drafter_configuration` (applying multi-lane `hc_mix`
/// indexing for Qwen4-MoE / Flash-Next checkpoints).
pub fn capture_tap_layer_ids(
    config: &Qwen3_5Config,
    drafter_configuration: &DFlashDrafterConfiguration,
) -> Vec<i32> {
    resolve_capture_tap_layer_ids(
        config.qwen4_exp_architecture().is_some(),
        drafter_configuration,
    )
}

/// Runs one speculative round against a `DraftRoundTarget`.
pub fn run_draft_tree_round<Target: DraftRoundTarget>(
    model: &Target,
    request_decoder_state: &mut RequestDecoderStateStack,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    draft_session: &mut DraftSession,
    round_request: &DraftTreeRoundRequest,
) -> Result<DraftTreeRoundOutcome, TextExecutionError> {
    let adapter = QwenDraftRoundModel::Shared(model);
    text_generation::speculative::draft_tree_round::run_draft_tree_round(
        &adapter,
        request_decoder_state,
        draft_runtime,
        draft_session,
        round_request,
    )
}
