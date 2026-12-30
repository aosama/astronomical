//! Context-window admission arithmetic shared by every request path.
//!
//! Input plus output tokens must fit the model's native position range; this
//! check is independent of any loaded tokenizer, so it lives beside the
//! tokenizer without being owned by it.

use super::tokenizer_error::Qwen3_5TokenizerError;

/// Validates combined input and output tokens against the model artifact's
/// native position range. The operator-configured context limit is advisory:
/// crossing it only records a server-side warning so agentic callers that
/// slightly overshoot (for example during compaction) are still served, while
/// the artifact window remains the only hard rejection boundary.
pub fn validate_context_token_count(
    input_token_count: usize,
    maximum_output_tokens: usize,
    hard_maximum_context_tokens: usize,
    advertised_context_tokens: usize,
) -> Result<(), Qwen3_5TokenizerError> {
    let total_context_tokens = input_token_count.checked_add(maximum_output_tokens).ok_or(
        Qwen3_5TokenizerError::TotalContextTooLarge {
            actual_total_context_tokens: usize::MAX,
            maximum_total_context_tokens: hard_maximum_context_tokens,
        },
    )?;
    if total_context_tokens > advertised_context_tokens {
        tracing::warn!(
            total_context_tokens,
            advertised_context_tokens,
            "request exceeds the configured context limit; serving anyway because it fits the model artifact context window"
        );
    }
    if total_context_tokens > hard_maximum_context_tokens {
        return Err(Qwen3_5TokenizerError::TotalContextTooLarge {
            actual_total_context_tokens: total_context_tokens,
            maximum_total_context_tokens: hard_maximum_context_tokens,
        });
    }
    Ok(())
}

/// Validates combined input and output tokens against the model artifact's
/// native position range and returns the effective runtime output-token budget.
///
/// An explicit caller or config cap (`Some(cap)`) must fit alongside the prompt
/// inside `hard_maximum_context_tokens`. When no cap was supplied (`None`),
/// admission only requires room for at least one output token and budgets the
/// remaining artifact context window clamped to `model_maximum_output_tokens`
/// and `u16::MAX`.
pub fn resolve_effective_context_output_budget(
    input_token_count: usize,
    requested_maximum_output_tokens: Option<u16>,
    model_maximum_output_tokens: usize,
    hard_maximum_context_tokens: usize,
    advertised_context_tokens: usize,
) -> Result<u16, Qwen3_5TokenizerError> {
    if let Some(explicit_maximum_output_tokens) = requested_maximum_output_tokens {
        validate_context_token_count(
            input_token_count,
            usize::from(explicit_maximum_output_tokens),
            hard_maximum_context_tokens,
            advertised_context_tokens,
        )?;
        return Ok(explicit_maximum_output_tokens);
    }
    if input_token_count >= advertised_context_tokens {
        tracing::warn!(
            input_token_count,
            advertised_context_tokens,
            "prompt meets or exceeds the configured context limit; serving anyway if it fits the model artifact context window"
        );
    }
    if input_token_count >= hard_maximum_context_tokens {
        return Err(Qwen3_5TokenizerError::TotalContextTooLarge {
            actual_total_context_tokens: input_token_count.saturating_add(1),
            maximum_total_context_tokens: hard_maximum_context_tokens,
        });
    }
    let remaining_context_tokens = hard_maximum_context_tokens - input_token_count;
    let effective_output_tokens = remaining_context_tokens
        .min(model_maximum_output_tokens)
        .min(usize::from(u16::MAX));
    Ok(u16::try_from(effective_output_tokens).unwrap_or(u16::MAX))
}
