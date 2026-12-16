//! Pure admission decisions for speculative decoding sessions.
//!
//! Speculation buys throughput only when its assumptions hold. These rules
//! decide, from request properties alone, whether one generation session may
//! run draft-and-verify: the engine must host a draft, and the request must
//! not combine verification with semantics the token-equality contract
//! cannot preserve. Greedy and sampled decoding, structured generation
//! constraints, active repetition penalties (via exact sequential prefix
//! masking and penalization during verification), and post-prefill multimodal
//! replies all preserve the exact target distribution; only unreproducible
//! sampling strategies and pending forced thinking transitions stay classic.
//! Everything here is values in, values out, so every rule is unit testable
//! without a graphics processor.

/// How the target picks one token after every verified row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationTokenChoice {
    /// The argmax: emitted tokens are exactly the classic greedy decode.
    HighestLogit,
    /// The keyed sample from the sampler's own distribution at these
    /// settings (top-k and top-p on the untempered logits, then the
    /// temperature): an exact draw from the classic sampled law.
    TopKTopP {
        temperature_thousandths: u16,
        top_k: u16,
        top_p_thousandths: u16,
    },
}

/// Properties of one generation request that speculation admission reads.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculationSessionRequestProperties {
    /// The request's sampling strategy when token-equality verification can
    /// reproduce it: greedy argmax, or top-k top-p sampling at the request's
    /// temperature. `None` means the strategy is not reproducible.
    pub sampling_strategy: Option<VerificationTokenChoice>,
    /// Structured generation applies per-token grammar masks sequentially
    /// along matched verified prefixes so every emitted token is legal and
    /// distribution-exact.
    pub structured_generation_is_active: bool,
    /// A forced thinking transition replaces the conditioned successor with
    /// a chosen token; the classic path handles those boundaries exactly.
    pub forced_thinking_transition_is_pending: bool,
    /// An active repetition penalty transforms each matched row's logits
    /// sequentially with the exact token history up to that row.
    pub repetition_penalty_is_active: bool,
    /// Visual embeddings are injected only during prompt prefill; once
    /// prefilled into `astro_decoder_state_cache`, decode is 1D text tokens.
    pub visual_embeddings_are_active: bool,
}

/// Whether one generation session may run speculative decoding.
#[must_use]
pub fn should_admit_speculation_for_session(
    request_properties: &SpeculationSessionRequestProperties,
) -> bool {
    request_properties.sampling_strategy.is_some()
        && !request_properties.forced_thinking_transition_is_pending
}

/// Maps one request sampling strategy onto the verification token choice
/// that reproduces it. Greedy maps to per-position argmax; top-k top-p
/// sampling maps to one tempered sample per position through the same
/// parameters. Every strategy the engine supports today is reproducible,
/// so this returns `None` only for future strategies.
#[must_use]
pub fn verification_token_choice_for_strategy(
    sampling_strategy: &crate::TextSamplingStrategy,
) -> Option<VerificationTokenChoice> {
    match sampling_strategy {
        crate::TextSamplingStrategy::HighestLogit => Some(VerificationTokenChoice::HighestLogit),
        crate::TextSamplingStrategy::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
            ..
        } => Some(VerificationTokenChoice::TopKTopP {
            temperature_thousandths: *temperature_thousandths,
            top_k: *top_k,
            top_p_thousandths: *top_p_thousandths,
        }),
    }
}

/// Whether an admitted session still drafts once its prompt prefix has been
/// restored from the `astro_ssd_prompt_cache`. The drafter conditions on
/// hidden rows the target taps while prefill computes the prompt's suffix; a
/// prompt restored to its last token leaves no row to tap, so that session
/// decodes classically.
#[must_use]
pub fn drafting_survives_prompt_restore(
    speculative_session_admitted: bool,
    restored_prompt_token_count: usize,
    prompt_token_count: usize,
) -> bool {
    speculative_session_admitted && restored_prompt_token_count < prompt_token_count
}
