//! Explicit per-geometry execution tuning policy for pure-ANE `bonsai-ane`.
//!
//! Compact `2B`/`4B` pure-ANE bundles (`hidden_channels <= 3,072`, such as
//! `Ternary-Bonsai-2-2B-ANE` and `Ternary-Bonsai-2-4B-ANE` at `H = 2,560`) run
//! single-token `reply_1` faster relative to fixed DFlash2 drafter + host Q8
//! selector overhead than `9B`+ bundles (`hidden_channels > 3,072`, such as
//! `Ternary-Bonsai-2-9B-ANE` at `H = 4,096`, where `114 ms / 78 ms ≈ 1.46`).
//! Both tiers enable the zero-drafter `ContextCopyProposer` fast path so
//! repeated code identifiers, imports, JSON keys, and prompt/reply suffixes
//! verify directly through `verify_<W>` with `0.0 GB` GPU memory and zero
//! drafter forward overhead.

/// Maximum hidden-channel width classified as a compact (`2B`/`4B`) pure-ANE
/// model (`Ternary-Bonsai-2-4B-ANE` uses `H = 2,560`).
pub const COMPACT_BONSAI_ANE_MAX_HIDDEN_CHANNELS: usize = 3_072;

/// Initial kept-tokens-per-round break-even threshold for compact (`2B`/`4B`)
/// pure-ANE models before empirical `round_ms / plain_token_ms` timings settle.
pub const COMPACT_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT: f64 = 1.52;

/// Initial kept-tokens-per-round break-even threshold for `9B`+ pure-ANE
/// models (`114 ms / 78 ms ≈ 1.46` measured on `Ternary-Bonsai-2-9B-ANE`).
pub const LARGE_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT: f64 = 1.45;

/// Minimum suffix match floor aligned with `ContextCopyProposer`'s 3-gram index.
pub const BONSAI_ANE_MINIMUM_CONTEXT_COPY_MATCH_TOKENS: usize = 3;

/// Explicit tuning parameters for a pure-ANE `bonsai-ane` model geometry.
///
/// Deliberately omits `Default` so every geometry tier specifies its DFlash2
/// break-even floor and zero-drafter context-copy parameters explicitly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BonsaiAneExecutionPolicy {
    pub initial_break_even_kept_per_round: f64,
    pub enable_zero_drafter_context_copy: bool,
    pub minimum_context_copy_match_tokens: usize,
}

const COMPACT_BONSAI_ANE_POLICY: BonsaiAneExecutionPolicy = BonsaiAneExecutionPolicy {
    initial_break_even_kept_per_round: COMPACT_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT,
    enable_zero_drafter_context_copy: true,
    minimum_context_copy_match_tokens: BONSAI_ANE_MINIMUM_CONTEXT_COPY_MATCH_TOKENS,
};

const LARGE_BONSAI_ANE_POLICY: BonsaiAneExecutionPolicy = BonsaiAneExecutionPolicy {
    initial_break_even_kept_per_round: LARGE_BONSAI_ANE_INITIAL_BREAK_EVEN_KEPT,
    enable_zero_drafter_context_copy: true,
    minimum_context_copy_match_tokens: BONSAI_ANE_MINIMUM_CONTEXT_COPY_MATCH_TOKENS,
};

/// Resolves the explicit [`BonsaiAneExecutionPolicy`] for a pure-ANE bundle
/// with `hidden_channels`.
#[must_use]
pub const fn resolve_bonsai_ane_execution_policy(
    hidden_channels: usize,
) -> BonsaiAneExecutionPolicy {
    if hidden_channels <= COMPACT_BONSAI_ANE_MAX_HIDDEN_CHANNELS {
        COMPACT_BONSAI_ANE_POLICY
    } else {
        LARGE_BONSAI_ANE_POLICY
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod policy_tests;
