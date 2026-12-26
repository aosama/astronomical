//! What drafting did for one reply on the engine, as status and
//! the reply's usage report it (issue #2582, #2667).

use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};

use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::inference_execution::mtp_reply_drafting::request_can_draft;
use crate::qwen3_5_text::model::Qwen3_5Model;

/// Model-level drafting capability context used to explain why a reply that
/// ran zero rounds did not draft.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct ReplyDraftingContext {
    pub(super) draft_load_skip_reason: Option<DraftingSkipReason>,
    pub(super) has_hosted_drafter: bool,
    pub(super) writes_replies_without_the_hosted_drafter: bool,
    pub(super) has_active_mtp: bool,
    pub(super) has_open_draft_tree_session: bool,
    pub(super) ended_in_payoff_cooldown: bool,
    pub(super) request_settings_allow_drafting: bool,
    pub(super) thinking_budget_exhausted: bool,
}

impl ReplyDraftingContext {
    fn from_request_and_model(
        active_request: &Qwen3_5EngineRequest,
        model: Option<&Qwen3_5Model>,
    ) -> Self {
        let reply_state = &active_request.engine_extension;
        let ended_in_payoff_cooldown = reply_state
            .draft_tree_drafting
            .as_ref()
            .is_some_and(
                crate::qwen3_5_text::inference_execution::draft_tree_reply_drafting::DraftTreeReplyDrafting::is_cooling_down,
            );
        Self {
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
            thinking_budget_exhausted: active_request.remaining_thinking_tokens_after_next()
                == Some(0),
        }
    }
}

/// The reply's rounds, drafts, kept drafts, and optional skip/pause reason
/// when it ends.
///
/// A reply that ends partway through a kept chain leaves decided tokens in
/// its drafter's queue. Every one but the last was counted as a kept draft
/// and never reached the reply; the last is the target's own next choice,
/// not a draft. Those are withdrawn, so the kept count never exceeds the
/// tokens the reply holds.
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
    let context = ReplyDraftingContext::from_request_and_model(active_request, model);
    reply_statistics.skip_reason = resolve_reply_skip_reason(
        reply_statistics.round_count,
        reply_state.drafting_skip_reason,
        context,
    );
    reply_statistics
}

/// Resolves the final per-reply skip or pause reason without needing a GPU.
pub(super) fn resolve_reply_skip_reason(
    round_count: u32,
    recorded_skip_reason: Option<DraftingSkipReason>,
    context: ReplyDraftingContext,
) -> Option<DraftingSkipReason> {
    if round_count > 0 {
        return context
            .ended_in_payoff_cooldown
            .then_some(DraftingSkipReason::PayoffStop);
    }
    if recorded_skip_reason.is_some() {
        return recorded_skip_reason;
    }
    if context.draft_load_skip_reason.is_some() {
        return context.draft_load_skip_reason;
    }
    if context.has_hosted_drafter {
        return hosted_drafter_skip_reason(context);
    }
    if context.has_active_mtp {
        return mtp_skip_reason(context);
    }
    None
}

fn hosted_drafter_skip_reason(context: ReplyDraftingContext) -> Option<DraftingSkipReason> {
    if context.writes_replies_without_the_hosted_drafter {
        return Some(DraftingSkipReason::DisabledForRequest);
    }
    if !context.request_settings_allow_drafting {
        return Some(DraftingSkipReason::RequestSettings);
    }
    if !context.has_open_draft_tree_session {
        return Some(DraftingSkipReason::NoPromptTaps);
    }
    Some(DraftingSkipReason::ReplyTooShort)
}

fn mtp_skip_reason(context: ReplyDraftingContext) -> Option<DraftingSkipReason> {
    if !context.request_settings_allow_drafting || context.thinking_budget_exhausted {
        return Some(DraftingSkipReason::RequestSettings);
    }
    Some(DraftingSkipReason::ReplyTooShort)
}

/// `recorded_statistics` with the kept drafts still waiting among
/// `undelivered_token_count` decided tokens taken back.
fn statistics_without_undelivered_drafts(
    recorded_statistics: RequestDraftingStatistics,
    undelivered_token_count: usize,
) -> RequestDraftingStatistics {
    let mut reply_statistics = recorded_statistics;
    let undelivered_draft_count = undelivered_token_count.saturating_sub(1);
    reply_statistics.withdraw_unsent_accepted_tokens(
        u32::try_from(undelivered_draft_count).unwrap_or(u32::MAX),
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

#[cfg(test)]
#[path = "reply_drafting_record_tests.rs"]
mod tests;
