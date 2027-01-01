//! Thin Qwen 3.5 / Qwen 4 adapter over
//! `text_generation::speculative::context_copy_proposer`.

pub(in crate::qwen3_5_text) use text_generation::speculative::context_copy_proposer::{
    ContextCopyProposer, MAXIMUM_WIDE_COPY_TOKENS, SuffixDraftExtension,
};

use crate::qwen3_5_core::text::shadow_codec::SuffixShadowResources;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;
use crate::qwen3_5_text::model::Qwen3_5Model;

/// Builds an indexed proposer for `active_request` using the loaded model's
/// wide-window capability and shared tokenizer shadow resources.
#[must_use]
pub(in crate::qwen3_5_text) fn context_copy_for_request(
    model: &Qwen3_5Model,
    active_request: &Qwen3_5EngineRequest,
) -> ContextCopyProposer {
    let shadow_resources: Option<&SuffixShadowResources> = model
        .base
        .optional_accelerators
        .suffix_shadow_resources
        .as_ref();
    let shadow_codec = shadow_resources.map(|resources| resources.codec.clone());
    let digit_zero_token_id = shadow_resources.and_then(|resources| resources.digit_zero_token_id);
    ContextCopyProposer::from_prompt(
        &active_request.input_token_ids,
        model.supports_wide_context_copy_window(),
        shadow_codec,
        digit_zero_token_id,
    )
}

/// Remaining output token budget after the current round's anchor token,
/// bounded by the active thinking budget.
#[must_use]
pub(in crate::qwen3_5_text) fn remaining_draft_budget(
    active_request: &Qwen3_5EngineRequest,
) -> usize {
    ContextCopyProposer::remaining_draft_budget(
        active_request.maximum_output_tokens.into(),
        active_request.generated_token_count.into(),
        active_request.remaining_thinking_tokens_after_next(),
    )
}
