//! Thin Qwen 3.5 / Qwen 4 adapter over
//! `text_generation::speculative::reply_drafting_record`.

use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};
use text_generation::speculative::reply_drafting_record::{
    ReplyDraftingContext, resolve_reply_skip_reason, statistics_without_undelivered_drafts,
};

use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::inference_execution::mtp_reply_drafting::request_can_draft;
use crate::qwen3_5_text::model::Qwen3_5Model;

fn reply_drafting_context(
    active_request: &Qwen3_5EngineRequest,
    model: Option<&Qwen3_5Model>,
) -> ReplyDraftingContext {
    let reply_state = &active_request.engine_extension;
    let ended_in_payoff_cooldown = reply_state
        .draft_tree_drafting
        .as_ref()
        .is_some_and(
            crate::qwen3_5_text::inference_execution::draft_tree_reply_drafting::DraftTreeReplyDrafting::is_cooling_down,
        );
    ReplyDraftingContext {
        draft_load_skip_reason: model
            .and_then(|loaded| loaded.base.optional_accelerators.draft_load_skip_reason),
        has_hosted_drafter: model
            .is_some_and(|loaded| loaded.optional_accelerators.draft_runtime.is_some()),
        writes_replies_without_the_hosted_drafter: model.is_some_and(|loaded| {
            loaded
                .reply_measurement
                .writes_replies_without_the_hosted_drafter
                .get()
        }),
        has_active_mtp: model.is_some_and(|loaded| loaded.mtp_draft_token_count() > 0),
        has_open_draft_tree_session: reply_state.draft_tree_drafting.is_some(),
        ended_in_payoff_cooldown,
        request_settings_allow_drafting: request_can_draft(active_request),
        thinking_budget_exhausted: active_request.remaining_thinking_tokens_after_next() == Some(0),
    }
}

/// The reply's rounds, drafts, kept drafts, and optional skip/pause reason
/// when it ends.
pub(in crate::qwen3_5_text::inference_execution) fn reply_drafting_statistics(
    active_request: &Qwen3_5EngineRequest,
    model: Option<&Qwen3_5Model>,
) -> RequestDraftingStatistics {
    let reply_state = &active_request.engine_extension;
    let draft_tree_undelivered_token_count = reply_state.draft_tree_drafting.as_ref().map_or(
        0,
        crate::qwen3_5_text::inference_execution::draft_tree_reply_drafting::DraftTreeReplyDrafting::undelivered_token_count,
    );
    let mtp_undelivered_token_count = reply_state.mtp_reply_drafting.as_ref().map_or(
        0,
        crate::qwen3_5_text::inference_execution::mtp_reply_drafting::MtpReplyDrafting::undelivered_token_count,
    );
    let mut reply_statistics = statistics_without_undelivered_drafts(
        reply_state.drafting_statistics,
        draft_tree_undelivered_token_count.max(mtp_undelivered_token_count),
    );
    let context = reply_drafting_context(active_request, model);
    reply_statistics.skip_reason = resolve_reply_skip_reason(
        reply_statistics.round_count,
        reply_state.drafting_skip_reason,
        context,
    );
    reply_statistics
}

/// Records why a draft-tree step was not admitted when `draft_tree_step_is_admitted`
/// returns `false`.
pub(in crate::qwen3_5_text::inference_execution) fn record_unadmitted_step_reason(
    active_request: &mut Qwen3_5EngineRequest,
    has_pending_tap_rows: bool,
) {
    let skip_reason = if has_pending_tap_rows {
        DraftingSkipReason::RequestSettings
    } else {
        DraftingSkipReason::NoPromptTaps
    };
    active_request.engine_extension.drafting_skip_reason = Some(skip_reason);
}

/// Records `ReplyTooShort` when a draft-tree reply terminates before running
/// its first drafted round.
pub(in crate::qwen3_5_text::inference_execution) fn record_terminal_skip_reason(
    active_request: &mut Qwen3_5EngineRequest,
) {
    if active_request
        .engine_extension
        .drafting_statistics
        .round_count
        == 0
    {
        active_request.engine_extension.drafting_skip_reason =
            Some(DraftingSkipReason::ReplyTooShort);
    }
}

/// Clears a transient `PayoffStop` once a resumed draft round succeeds, so
/// `PayoffStop` only marks replies that finished in cooldown.
pub(in crate::qwen3_5_text::inference_execution) fn clear_recovered_payoff_stop(
    active_request: &mut Qwen3_5EngineRequest,
) {
    if active_request.engine_extension.drafting_skip_reason == Some(DraftingSkipReason::PayoffStop)
    {
        active_request.engine_extension.drafting_skip_reason = None;
    }
}
