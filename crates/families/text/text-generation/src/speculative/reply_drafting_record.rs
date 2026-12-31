//! Pure reply-drafting statistics and skip-reason resolution shared across
//! text model families (issue #2582, #2667).

use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};

/// Model-level drafting capability context used to explain why a reply that
/// ran zero rounds did not draft.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReplyDraftingContext {
    pub draft_load_skip_reason: Option<DraftingSkipReason>,
    pub has_hosted_drafter: bool,
    pub writes_replies_without_the_hosted_drafter: bool,
    pub has_active_mtp: bool,
    pub has_open_draft_tree_session: bool,
    pub ended_in_payoff_cooldown: bool,
    pub request_settings_allow_drafting: bool,
    pub thinking_budget_exhausted: bool,
}

/// Resolves the final per-reply skip or pause reason without needing a GPU.
#[must_use]
pub fn resolve_reply_skip_reason(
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
#[must_use]
pub fn statistics_without_undelivered_drafts(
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

#[cfg(test)]
#[path = "reply_drafting_record_tests.rs"]
mod tests;
