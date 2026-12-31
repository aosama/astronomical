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
        artifact_validation::resolve_model_id(requested_model_id, &[loaded_model_id]);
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
    effective_max_output_tokens: u16,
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
            effective_max_output_tokens,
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
        if usize::from(effective_max_output_tokens) < minimum_bounded_output_tokens {
            return Err(Qwen3_5TokenizerError::ThinkingBudgetOutputReservation {
                max_output_tokens: effective_max_output_tokens,
                thinking_budget: effective_allowance,
                transition_token_count,
            });
        }
        if Some(effective_allowance) != requested_thinking_budget {
            tracing::warn!(
                request_id = chat_generation_command.request_id.value(),
                requested_thinking_budget = requested_thinking_budget.unwrap_or(0),
                effective_thinking_budget = effective_allowance,
                max_output_tokens = effective_max_output_tokens,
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

/// Filters resolved breakpoint offsets strictly inside `1..prompt_token_count`,
/// sorts ascending, and removes duplicates.
pub(super) fn normalize_pinned_prefix_token_offsets(
    mut pinned_offsets: Vec<usize>,
    prompt_token_count: usize,
) -> Vec<usize> {
    pinned_offsets.retain(|offset| *offset > 0 && *offset < prompt_token_count);
    pinned_offsets.sort_unstable();
    pinned_offsets.dedup();
    pinned_offsets
}

/// Assembles a `TextInferenceRequest` from chat command settings, model sampler
/// defaults, thinking configuration, and normalized pinned-prefix breakpoints.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_text_inference_request(
    chat_generation_command: &ChatGenerationCommand,
    effective_max_output_tokens: u16,
    model_sampler_config: &super::sampler_config::Qwen3_5SamplerConfig,
    image_pad_token_id: u32,
    enable_thinking: bool,
    effective_thinking_allowance: Option<u16>,
    forced_thinking_transition_token_ids: Vec<u32>,
    natural_reasoning_end_token_ids: Vec<u32>,
    input_token_ids: Vec<u32>,
    pinned_prefix_token_offsets: Vec<usize>,
) -> text_generation::TextInferenceRequest {
    let model_top_k = clamp_model_top_k(model_sampler_config.model_top_k);
    text_generation::TextInferenceRequest::new_sampling_with_top_k(
        chat_generation_command.request_id,
        input_token_ids,
        effective_max_output_tokens,
        chat_generation_command
            .settings
            .temperature_thousandths
            .unwrap_or(model_sampler_config.temperature_thousandths),
        model_top_k,
        chat_generation_command
            .settings
            .top_p_thousandths
            .unwrap_or(model_sampler_config.top_p_thousandths),
        chat_generation_command.settings.seed,
    )
    .with_image_pad_token_id(image_pad_token_id)
    // The config layer fills this request omission before it ever reaches
    // the worker, so the artifact-authored value here is the last default
    // in the ladder: request > config > artifact > neutral 1.0.
    .with_repetition_penalty_thousandths(
        chat_generation_command
            .settings
            .repetition_penalty_thousandths
            .unwrap_or(model_sampler_config.repetition_penalty_thousandths),
    )
    .with_thinking_configuration(
        enable_thinking,
        effective_thinking_allowance,
        forced_thinking_transition_token_ids,
        natural_reasoning_end_token_ids,
    )
    .with_pinned_prefix_token_offsets(pinned_prefix_token_offsets)
}

/// Compiles and attaches a structured-generation token constraint onto an
/// inference request using the loaded tokenizer's vocabulary and choice encodings.
pub(super) fn attach_structured_generation_constraint(
    tokenizer: &super::tokenizer_backend::TokenizerBackend,
    inference_request: text_generation::TextInferenceRequest,
    structured_generation: &ipc_protocol::StructuredGenerationConstraint,
    vocabulary_pieces: Vec<String>,
    stop_token_ids: Vec<u32>,
) -> Result<text_generation::TextInferenceRequest, Qwen3_5TokenizerError> {
    let encoded_choice_sequences = encoded_choice_token_sequences(tokenizer, structured_generation);
    let structured_token_constraint =
        crate::structured_generation::StructuredTokenConstraint::compile(
            structured_generation,
            vocabulary_pieces,
            stop_token_ids,
            encoded_choice_sequences,
        )
        .map_err(
            |compile_reason| Qwen3_5TokenizerError::StructuredConstraintCompile {
                reason: compile_reason,
            },
        )?;
    Ok(inference_request.with_structured_generation(structured_token_constraint))
}

fn encoded_choice_token_sequences(
    tokenizer: &super::tokenizer_backend::TokenizerBackend,
    structured_generation: &ipc_protocol::StructuredGenerationConstraint,
) -> Vec<Vec<u32>> {
    let ipc_protocol::StructuredGenerationConstraint::Choice { choices } = structured_generation
    else {
        return Vec::new();
    };
    let mut encoded_choice_sequences = Vec::new();
    for choice in choices {
        for choice_text in [choice.clone(), format!(" {choice}")] {
            let Ok(token_ids) = tokenizer.encode(&choice_text, false) else {
                continue;
            };
            if token_ids.is_empty() {
                continue;
            }
            if !encoded_choice_sequences
                .iter()
                .any(|existing_token_ids| existing_token_ids == &token_ids)
            {
                encoded_choice_sequences.push(token_ids);
            }
        }
    }
    encoded_choice_sequences
}
