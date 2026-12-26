use super::{DraftingSkipReason, RequestDraftingStatistics};

#[test]
fn should_count_rounds_guesses_and_kept_words() {
    let mut reply_drafting = RequestDraftingStatistics::default();
    assert!(!reply_drafting.has_drafted());
    assert!(!reply_drafting.has_report());
    reply_drafting.record_round(3, 2);
    reply_drafting.record_round(3, 0);
    assert_eq!(reply_drafting.round_count, 2);
    assert_eq!(reply_drafting.drafted_token_count, 6);
    assert_eq!(reply_drafting.accepted_token_count, 2);
    assert_eq!(reply_drafting.rejected_token_count(), 4);
    assert!(reply_drafting.has_drafted());
    assert!(reply_drafting.has_report());
}

#[test]
fn should_add_replies_into_session_totals_without_overflowing_or_propagating_skip_reason() {
    let mut session_drafting = RequestDraftingStatistics {
        round_count: u32::MAX,
        drafted_token_count: 10,
        accepted_token_count: 4,
        skip_reason: None,
    };
    session_drafting.accumulate(&RequestDraftingStatistics {
        round_count: 1,
        drafted_token_count: 3,
        accepted_token_count: 3,
        skip_reason: Some(DraftingSkipReason::PayoffStop),
    });
    assert_eq!(session_drafting.round_count, u32::MAX);
    assert_eq!(session_drafting.drafted_token_count, 13);
    assert_eq!(session_drafting.accepted_token_count, 7);
    assert_eq!(session_drafting.skip_reason, None);
}

#[test]
fn should_count_unsent_kept_guesses_as_thrown_away() {
    let mut reply_drafting = RequestDraftingStatistics::default();
    reply_drafting.record_round(3, 3);
    reply_drafting.withdraw_unsent_accepted_tokens(2);
    assert_eq!(reply_drafting.accepted_token_count, 1);
    assert_eq!(reply_drafting.rejected_token_count(), 2);
}

#[test]
fn should_never_withdraw_more_than_was_kept() {
    let mut reply_drafting = RequestDraftingStatistics::default();
    reply_drafting.record_round(3, 1);
    reply_drafting.withdraw_unsent_accepted_tokens(5);
    assert_eq!(reply_drafting.accepted_token_count, 0);
    assert_eq!(reply_drafting.rejected_token_count(), 3);
}

#[test]
fn should_report_skipped_reply_without_claiming_rounds_ran() {
    let skipped = RequestDraftingStatistics::skipped(DraftingSkipReason::BreakEvenSkip);
    assert!(!skipped.has_drafted());
    assert!(skipped.has_report());
    let serialized = serde_json::to_string(&skipped).expect("skipped report serializes");
    assert_eq!(
        serialized,
        r#"{"round_count":0,"drafted_token_count":0,"accepted_token_count":0,"skip_reason":"break_even_skip"}"#
    );
    let round_tripped: RequestDraftingStatistics =
        serde_json::from_str(&serialized).expect("skipped report deserializes");
    assert_eq!(round_tripped, skipped);
}

#[test]
fn should_omit_skip_reason_when_none_and_accept_legacy_json_without_skip_reason() {
    let serialized =
        serde_json::to_string(&RequestDraftingStatistics::NONE).expect("empty report serializes");
    assert_eq!(
        serialized,
        r#"{"round_count":0,"drafted_token_count":0,"accepted_token_count":0}"#
    );
    let deserialized: RequestDraftingStatistics =
        serde_json::from_str(&serialized).expect("legacy json deserializes");
    assert_eq!(deserialized, RequestDraftingStatistics::NONE);
}

#[test]
fn should_match_serde_names_for_every_skip_reason_variant() {
    let all_reasons = [
        DraftingSkipReason::KernelsUnavailable,
        DraftingSkipReason::DrafterUnavailable,
        DraftingSkipReason::RequestSettings,
        DraftingSkipReason::BreakEvenSkip,
        DraftingSkipReason::PayoffStop,
        DraftingSkipReason::NoPromptTaps,
        DraftingSkipReason::ReplyTooShort,
        DraftingSkipReason::DisabledForRequest,
    ];
    for reason in all_reasons {
        let serialized = serde_json::to_string(&reason).expect("reason serializes");
        assert_eq!(serialized, format!("\"{}\"", reason.as_str()));
        assert!(!reason.human_description().is_empty());
    }
}
