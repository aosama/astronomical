use ipc_protocol::{DraftingSkipReason, RequestDraftingStatistics};

use super::{
    ReplyDraftingContext, resolve_reply_skip_reason, statistics_without_undelivered_drafts,
};

fn two_rounds_keeping_six_of_eight() -> RequestDraftingStatistics {
    let mut recorded_statistics = RequestDraftingStatistics::NONE;
    recorded_statistics.record_round(4, 4);
    recorded_statistics.record_round(4, 2);
    recorded_statistics
}

fn default_hosted_context() -> ReplyDraftingContext {
    ReplyDraftingContext {
        has_hosted_drafter: true,
        request_settings_allow_drafting: true,
        ..ReplyDraftingContext::default()
    }
}

#[test]
fn should_report_every_kept_draft_when_the_reply_delivered_all_it_decided() {
    let reply_statistics =
        statistics_without_undelivered_drafts(two_rounds_keeping_six_of_eight(), 0);

    assert_eq!(reply_statistics.round_count, 2);
    assert_eq!(reply_statistics.drafted_token_count, 8);
    assert_eq!(reply_statistics.accepted_token_count, 6);
}

#[test]
fn should_not_take_back_the_targets_own_choice_left_waiting() {
    // Edge: one waiting token is the target's next choice, not a draft.
    let reply_statistics =
        statistics_without_undelivered_drafts(two_rounds_keeping_six_of_eight(), 1);

    assert_eq!(reply_statistics.accepted_token_count, 6);
}

#[test]
fn should_take_back_kept_drafts_the_reply_ended_before_delivering() {
    let reply_statistics =
        statistics_without_undelivered_drafts(two_rounds_keeping_six_of_eight(), 3);

    assert_eq!(reply_statistics.accepted_token_count, 4);
    assert_eq!(reply_statistics.rejected_token_count(), 4);
}

#[test]
fn should_never_report_fewer_than_no_kept_drafts() {
    // Negative: more waiting tokens than drafts were kept cannot go below zero.
    let reply_statistics =
        statistics_without_undelivered_drafts(two_rounds_keeping_six_of_eight(), 40);

    assert_eq!(reply_statistics.accepted_token_count, 0);
    assert_eq!(reply_statistics.drafted_token_count, 8);
}

#[test]
fn should_report_no_drafting_for_a_reply_that_ran_no_round() {
    let reply_statistics =
        statistics_without_undelivered_drafts(RequestDraftingStatistics::NONE, 0);

    assert!(!reply_statistics.has_drafted());
}

#[test]
fn should_report_none_when_no_drafter_or_mtp_applies() {
    assert_eq!(
        resolve_reply_skip_reason(0, None, ReplyDraftingContext::default()),
        None
    );
}

#[test]
fn should_report_payoff_stop_only_when_reply_ended_in_cooldown() {
    let mut context = default_hosted_context();
    assert_eq!(
        resolve_reply_skip_reason(5, Some(DraftingSkipReason::PayoffStop), context),
        None
    );
    context.ended_in_payoff_cooldown = true;
    assert_eq!(
        resolve_reply_skip_reason(5, None, context),
        Some(DraftingSkipReason::PayoffStop)
    );
}

#[test]
fn should_prefer_recorded_skip_reason_and_load_failure_reason() {
    let context = ReplyDraftingContext {
        draft_load_skip_reason: Some(DraftingSkipReason::KernelsUnavailable),
        ..default_hosted_context()
    };
    assert_eq!(
        resolve_reply_skip_reason(0, Some(DraftingSkipReason::BreakEvenSkip), context),
        Some(DraftingSkipReason::BreakEvenSkip)
    );
    assert_eq!(
        resolve_reply_skip_reason(0, None, context),
        Some(DraftingSkipReason::KernelsUnavailable)
    );
}

#[test]
fn should_classify_hosted_drafter_zero_round_fallbacks() {
    let mut disabled = default_hosted_context();
    disabled.writes_replies_without_the_hosted_drafter = true;
    assert_eq!(
        resolve_reply_skip_reason(0, None, disabled),
        Some(DraftingSkipReason::DisabledForRequest)
    );

    let mut request_blocked = default_hosted_context();
    request_blocked.request_settings_allow_drafting = false;
    assert_eq!(
        resolve_reply_skip_reason(0, None, request_blocked),
        Some(DraftingSkipReason::RequestSettings)
    );

    assert_eq!(
        resolve_reply_skip_reason(0, None, default_hosted_context()),
        Some(DraftingSkipReason::NoPromptTaps)
    );

    let mut opened = default_hosted_context();
    opened.has_open_draft_tree_session = true;
    assert_eq!(
        resolve_reply_skip_reason(0, None, opened),
        Some(DraftingSkipReason::ReplyTooShort)
    );
}

#[test]
fn should_classify_active_mtp_zero_round_fallbacks() {
    let mut mtp = ReplyDraftingContext {
        has_active_mtp: true,
        request_settings_allow_drafting: true,
        ..ReplyDraftingContext::default()
    };
    assert_eq!(
        resolve_reply_skip_reason(0, None, mtp),
        Some(DraftingSkipReason::ReplyTooShort)
    );
    mtp.thinking_budget_exhausted = true;
    assert_eq!(
        resolve_reply_skip_reason(0, None, mtp),
        Some(DraftingSkipReason::RequestSettings)
    );
}
