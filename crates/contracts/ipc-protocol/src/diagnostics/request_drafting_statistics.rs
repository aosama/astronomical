//! What drafting did for one reply, and summed over a session.

use serde::{Deserialize, Serialize};

/// Why a reply on a drafter-capable model did not draft (or paused drafting
/// before finishing). Serialized as stable snake_case strings across IPC and
/// the OpenAI-compatible usage payload.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftingSkipReason {
    /// A drafter pairs, but this Mac's GPU cannot run the drafting kernels.
    KernelsUnavailable,
    /// A drafter pairs, but failed to load (for example, insufficient memory
    /// under the active ceiling).
    DrafterUnavailable,
    /// The request's own settings prevented a drafted round (for example, a
    /// forced thinking transition or exhausted thinking budget).
    RequestSettings,
    /// Prior rounds on this model did not keep enough tokens to beat plain
    /// decoding, so this reply skipped rounds until the next retry.
    BreakEvenSkip,
    /// Rounds started but fell below the learned break-even and cooled down
    /// on plain tokens.
    PayoffStop,
    /// No prompt hidden-state taps were captured for the drafter (for example,
    /// the prompt was restored whole from the `astro_ssd_prompt_cache`).
    NoPromptTaps,
    /// The reply ended or was cancelled before a drafted round could run.
    ReplyTooShort,
    /// Drafting was deliberately held back for this request.
    DisabledForRequest,
}

impl DraftingSkipReason {
    /// The exact snake_case wire string matching `serde(rename_all = "snake_case")`.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::KernelsUnavailable => "kernels_unavailable",
            Self::DrafterUnavailable => "drafter_unavailable",
            Self::RequestSettings => "request_settings",
            Self::BreakEvenSkip => "break_even_skip",
            Self::PayoffStop => "payoff_stop",
            Self::NoPromptTaps => "no_prompt_taps",
            Self::ReplyTooShort => "reply_too_short",
            Self::DisabledForRequest => "disabled_for_request",
        }
    }

    /// Plain-English explanation for CLI status and Observatory.
    #[must_use]
    pub const fn human_description(&self) -> &'static str {
        match self {
            Self::KernelsUnavailable => "this Mac's GPU cannot run the drafting kernels",
            Self::DrafterUnavailable => "the draft model could not load under current limits",
            Self::RequestSettings => "request settings prevented drafting",
            Self::BreakEvenSkip => "draft rounds have not paid off on this model yet",
            Self::PayoffStop => "draft rounds fell below break-even and switched to plain decoding",
            Self::NoPromptTaps => "no prompt hidden states were available for the draft model",
            Self::ReplyTooShort => "the reply ended before a draft round ran",
            Self::DisabledForRequest => "drafting was disabled for this request",
        }
    }
}

/// What drafting did for one reply: how many rounds it ran, how many words
/// the drafter guessed, how many of those the model kept as its own, and why
/// it skipped or paused drafting when applicable.
/// A reply on a model without a drafter reports none of this.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RequestDraftingStatistics {
    pub round_count: u32,
    pub drafted_token_count: u32,
    pub accepted_token_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_reason: Option<DraftingSkipReason>,
}

impl RequestDraftingStatistics {
    /// No round run yet: where a session's tally starts.
    pub const NONE: Self = Self {
        round_count: 0,
        drafted_token_count: 0,
        accepted_token_count: 0,
        skip_reason: None,
    };

    /// A reply that ran no drafted rounds because of `skip_reason`.
    #[must_use]
    pub const fn skipped(skip_reason: DraftingSkipReason) -> Self {
        Self {
            round_count: 0,
            drafted_token_count: 0,
            accepted_token_count: 0,
            skip_reason: Some(skip_reason),
        }
    }

    /// Counts one round's guesses and the ones kept.
    pub fn record_round(&mut self, drafted_token_count: u32, accepted_token_count: u32) {
        self.round_count = self.round_count.saturating_add(1);
        self.drafted_token_count = self.drafted_token_count.saturating_add(drafted_token_count);
        self.accepted_token_count = self
            .accepted_token_count
            .saturating_add(accepted_token_count);
    }

    /// Moves kept guesses that never reached the reply, because it ended
    /// partway through a kept chain, to the thrown-away side, so the kept
    /// count never exceeds the words the reply holds.
    pub fn withdraw_unsent_accepted_tokens(&mut self, unsent_accepted_token_count: u32) {
        self.accepted_token_count = self
            .accepted_token_count
            .saturating_sub(unsent_accepted_token_count);
    }

    /// Guesses the model did not keep.
    #[must_use]
    pub const fn rejected_token_count(&self) -> u32 {
        self.drafted_token_count
            .saturating_sub(self.accepted_token_count)
    }

    /// Adds another reply's figures, for session totals. Per-reply skip
    /// reasons are never carried into session totals.
    pub fn accumulate(&mut self, other_reply: &Self) {
        self.round_count = self.round_count.saturating_add(other_reply.round_count);
        self.drafted_token_count = self
            .drafted_token_count
            .saturating_add(other_reply.drafted_token_count);
        self.accepted_token_count = self
            .accepted_token_count
            .saturating_add(other_reply.accepted_token_count);
    }

    /// Whether any round ran.
    #[must_use]
    pub const fn has_drafted(&self) -> bool {
        self.round_count > 0
    }

    /// Whether this reply has something to report: either it ran at least one
    /// round, or it recorded why it skipped drafting.
    #[must_use]
    pub const fn has_report(&self) -> bool {
        self.round_count > 0 || self.skip_reason.is_some()
    }
}

#[cfg(test)]
#[path = "request_drafting_statistics_tests.rs"]
mod tests;
