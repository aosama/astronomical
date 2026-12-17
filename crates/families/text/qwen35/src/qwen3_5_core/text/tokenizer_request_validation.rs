//! Chat-command model identity, thinking-budget, and sampler top-k validation
//! helpers used by `Qwen3_5Tokenizer`.

use ipc_protocol::ChatGenerationCommand;

use super::tokenizer_error::Qwen3_5TokenizerError;

/// Rejects a chat command whose requested model ID does not resolve to the
/// loaded model's leaf-only ID.
///
/// Clients may send "org/model-name" (e.g. "astronomical/fake-mixture-of-experts")
/// while internally the model ID is just the leaf name (e.g. "fake-mixture-of-experts").
pub(super) fn reject_mismatched_model_id(
    requested_model_id: &str,
    loaded_model_id: &str,
) -> Result<(), Qwen3_5TokenizerError> {
    let resolved_requested_model_id =
        config::resolve_model_id(requested_model_id, &[loaded_model_id]);
    if resolved_requested_model_id != loaded_model_id {
        return Err(Qwen3_5TokenizerError::ModelIdMismatch {
            actual_model_id: requested_model_id.to_owned(),
        });
    }
    Ok(())
}

/// Validates that the effective thinking allowance still fits inside the
/// caller's output budget once the forced-transition reservation and one
/// visible answer token are counted, returning the effective allowance.
///
/// Checkpoints with native trained reasoning-effort levels (Qwen4 MoE) skip
/// effort-derived fallback budgets so their native effort prompt governs
/// reasoning length, while still honoring explicit numeric thinking budgets.
pub(super) fn validate_thinking_budget_against_output_reservation(
    chat_generation_command: &ChatGenerationCommand,
    enable_thinking: bool,
    supports_native_reasoning_efforts: bool,
    transition_token_count: usize,
) -> Result<Option<u16>, Qwen3_5TokenizerError> {
    let requested_thinking_budget = if supports_native_reasoning_efforts
        && chat_generation_command
            .settings
            .is_thinking_budget_effort_fallback
    {
        None
    } else {
        chat_generation_command.settings.thinking_budget
    };
    let effective_thinking_allowance =
        super::thinking_allowance::resolve_effective_thinking_allowance(
            requested_thinking_budget,
            enable_thinking,
            chat_generation_command.settings.max_output_tokens,
            transition_token_count,
        );
    if let Some(effective_allowance) = effective_thinking_allowance
        && requested_thinking_budget.is_some_and(|budget| enable_thinking && budget > 0)
    {
        let minimum_bounded_output_tokens =
            super::thinking_allowance::effective_thinking_reservation_token_count(
                effective_thinking_allowance,
                transition_token_count,
            )
            .unwrap_or(usize::MAX);
        if usize::from(chat_generation_command.settings.max_output_tokens)
            < minimum_bounded_output_tokens
        {
            return Err(Qwen3_5TokenizerError::ThinkingBudgetOutputReservation {
                max_output_tokens: chat_generation_command.settings.max_output_tokens,
                thinking_budget: effective_allowance,
                transition_token_count,
            });
        }
        if Some(effective_allowance) != requested_thinking_budget {
            tracing::warn!(
                request_id = chat_generation_command.request_id.value(),
                requested_thinking_budget = requested_thinking_budget.unwrap_or(0),
                effective_thinking_budget = effective_allowance,
                max_output_tokens = chat_generation_command.settings.max_output_tokens,
                "clamped the thinking allowance to fit the requested output budget"
            );
        }
    }
    Ok(effective_thinking_allowance)
}

/// Falls back to the neutral top-k default when the artifact-authored value is
/// zero, negative, or outside the sampler's u16 range.
pub(super) fn clamp_model_top_k(configured_model_top_k: i32) -> u16 {
    match u16::try_from(configured_model_top_k) {
        Ok(model_top_k) if model_top_k > 0 => model_top_k,
        _ => 20,
    }
}
