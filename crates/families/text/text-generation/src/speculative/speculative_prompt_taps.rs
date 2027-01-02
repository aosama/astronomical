//! Shared prompt-stretch hidden-state tap capture and drafting-session
//! admission helpers for DFlash2 speculative decoding.

use std::collections::VecDeque;

use engine_core::speculative_decoding::draft_policy::DenseBlockWidener;
use ipc_protocol::DraftingSkipReason;
use mlx_bridge::MlxArray;

use super::speculative_decode_driver::{
    ReplyDraftingState, SpeculativeDecodeModel, SpeculativeRequestExtension,
};
use crate::TextSamplingStrategy;
use crate::engine_request::TextEngineRequest;
use crate::model::TextServingModel;
use crate::sampling_seed::{current_time_millis_since_unix_epoch, resolve_sampling_seed};
use crate::speculative::context_copy_proposer::ContextCopyProposer;
use crate::speculative::draft_round_payoff::DraftRoundPayoff;
use crate::speculative::draft_session::DraftSession;
use crate::speculative::draft_tree_round::resolve_capture_tap_layer_ids;
use crate::speculative::speculation_session_admission::{
    SpeculationSessionRequestProperties, should_admit_speculation_for_session,
    verification_token_choice_for_strategy,
};

/// Returns whether a request's sampling, constraint, and modality settings
/// permit DFlash2 speculative drafting.
pub fn request_allows_drafting(
    active_request: &TextEngineRequest<SpeculativeRequestExtension>,
) -> bool {
    should_admit_speculation_for_session(&SpeculationSessionRequestProperties {
        sampling_strategy: verification_token_choice_for_strategy(
            &active_request.sampling_strategy,
        ),
        structured_generation_is_active: active_request.structured_generation.is_some(),
        forced_thinking_transition_is_pending: active_request.is_forcing_thinking_transition(),
        repetition_penalty_is_active: active_request.repetition_penalty_thousandths != 1_000,
        visual_embeddings_are_active: active_request.has_visual_inputs,
    })
}

/// Caps the drafter's configured context horizon to `max_rows` when unset or
/// larger than the family's multi-stretch prompt tap budget.
pub const fn capped_prompt_tap_horizon(configured_limit: Option<i32>, max_rows: i32) -> i32 {
    match configured_limit {
        Some(limit) if limit > 0 && limit < max_rows => limit,
        _ => max_rows,
    }
}

/// Opens a [`ReplyDraftingState`] on `active_request` if none exists yet.
pub fn ensure_reply_drafting_session<M: SpeculativeDecodeModel>(
    loaded: &M,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
) {
    if active_request.engine_extension.drafting.is_some() {
        return;
    }
    let keyed_seed = match active_request.sampling_strategy {
        TextSamplingStrategy::HighestLogit => 0,
        TextSamplingStrategy::TopKTopP { seed, .. } => {
            resolve_sampling_seed(seed, current_time_millis_since_unix_epoch)
        }
    };
    let mut session = DraftSession::new(keyed_seed);
    loaded.configure_draft_session(&mut session, &active_request.input_token_ids);
    let context_copy =
        ContextCopyProposer::from_prompt(&active_request.input_token_ids, true, None, None);
    active_request.engine_extension.drafting = Some(ReplyDraftingState {
        session,
        emission_queue: VecDeque::new(),
        payoff: DraftRoundPayoff::default(),
        tokens_decided_by_last_step: 0,
        last_round_elapsed: None,
        context_copy,
        dense_block_widener: DenseBlockWidener::new(),
        has_indexed_first_reply_token: false,
    });
}

/// Decides whether a prompt prefill stretch intersects the drafter's trailing
/// context window, opening a [`ReplyDraftingState`] and returning
/// `(tap_layer_ids, keep_from_token_offset)` when taps should be captured.
pub fn prepare_prompt_stretch_tap_capture<M: SpeculativeDecodeModel>(
    loaded: &M,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    prefill_start: usize,
    stretch_token_count: usize,
    prompt_token_count: usize,
    max_horizon_rows: i32,
) -> Option<(Vec<i32>, usize)> {
    let Some(draft_runtime) = loaded.draft_runtime() else {
        if let Some(skip_reason) = loaded.draft_load_skip_reason() {
            active_request.engine_extension.drafting_skip_reason = Some(skip_reason);
        }
        return None;
    };
    if !request_allows_drafting(active_request) {
        active_request.engine_extension.drafting_skip_reason =
            Some(DraftingSkipReason::RequestSettings);
        return None;
    }
    let horizon = capped_prompt_tap_horizon(
        draft_runtime.drafter_configuration.context_row_limit(),
        max_horizon_rows,
    );
    let remaining_tokens = prompt_token_count.saturating_sub(prefill_start);
    let prompt_end_position =
        u64::from(active_request.next_position_tokens).saturating_add(remaining_tokens as u64);
    let minimum_kept_position =
        prompt_end_position.saturating_sub(u64::try_from(horizon.max(1)).unwrap_or(1));
    let stretch_start_pos = u64::from(active_request.next_position_tokens);
    let stretch_end_pos = stretch_start_pos.saturating_add(stretch_token_count as u64);
    if stretch_end_pos <= minimum_kept_position {
        return None;
    }
    ensure_reply_drafting_session(loaded, active_request);
    let keep_from_token_offset =
        usize::try_from(minimum_kept_position.saturating_sub(stretch_start_pos)).unwrap_or(0);
    let tap_layer_ids = resolve_capture_tap_layer_ids(false, &draft_runtime.drafter_configuration);
    Some((tap_layer_ids, keep_from_token_offset))
}

/// Appends captured prompt-stretch taps to the request's [`DraftSession`];
/// disables drafting cleanly if taps are absent or fail to append.
pub fn append_prompt_stretch_taps<M: SpeculativeDecodeModel>(
    loaded: &M,
    active_request: &mut TextEngineRequest<SpeculativeRequestExtension>,
    captured_layer_taps: &[MlxArray],
    first_tap_position: i32,
    max_horizon_rows: i32,
) {
    let Some(draft_runtime) = loaded.draft_runtime() else {
        return;
    };
    if captured_layer_taps.is_empty() {
        active_request.engine_extension.drafting_skip_reason =
            Some(DraftingSkipReason::NoPromptTaps);
        active_request.engine_extension.drafting = None;
        return;
    }
    let Some(drafting) = active_request.engine_extension.drafting.as_mut() else {
        return;
    };
    let horizon = capped_prompt_tap_horizon(
        draft_runtime.drafter_configuration.context_row_limit(),
        max_horizon_rows,
    );
    let runtime = TextServingModel::runtime(loaded);
    let append_outcome = drafting
        .session
        .append_tap_rows(
            runtime,
            Some(horizon),
            captured_layer_taps,
            first_tap_position,
        )
        .and_then(|()| drafting.session.evaluate_pending_tap_rows(runtime));
    if let Err(tap_error) = append_outcome {
        tracing::warn!(%tap_error, "failed to append prompt taps to DFlash2 session");
        active_request.engine_extension.drafting_skip_reason =
            Some(DraftingSkipReason::NoPromptTaps);
        active_request.engine_extension.drafting = None;
    }
}
