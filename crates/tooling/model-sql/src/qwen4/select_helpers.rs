//! Conversational Qwen 4 chat-template framing, multi-step retraction token
//! filtering, and answer provenance / hallucination classification (`#3517`).

use std::collections::BTreeSet;
use std::path::Path;

use qwen35::Qwen3_5Tokenizer;

use crate::dml::{
    AnswerProvenance, AnswerProvenanceKind, PromptFraming, SelectRequest, TriggeredVirtualExpert,
};
use crate::error::ModelSqlError;
use crate::explain::PredictedTokenCandidate;
use crate::patch::{
    KnowledgeEntryKind, ModelPatchStore, build_way2_cartridge_prefix,
    collect_matching_retraction_token_ids,
};

use super::explain_metrics::map_execution_error;

const CONFIDENT_BASE_PROBABILITY_THRESHOLD: f32 = 0.35;

pub(super) struct PreparedSelectInputs {
    pub patch_store: ModelPatchStore,
    pub use_way1: bool,
    pub use_way2: bool,
    pub effective_framing: PromptFraming,
    pub active_tokens: Vec<u32>,
    pub stop_token_id: Option<u32>,
    pub blocked_retraction_ids: BTreeSet<u32>,
}

pub(super) fn prepare_select_inputs(
    tokenizer: &Qwen3_5Tokenizer,
    patch_path: Option<&Path>,
    request: &SelectRequest,
) -> Result<PreparedSelectInputs, ModelSqlError> {
    if request.prompt.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "SELECT requires a non-empty prompt".to_owned(),
        });
    }
    let patch_store = match patch_path {
        Some(path) => ModelPatchStore::load(path)?,
        None => ModelPatchStore::empty("qwen4"),
    };
    let use_way1 = request.mode.uses_reflex_override();
    let use_way2 = request.mode.uses_session_cartridge() && !patch_store.records.is_empty();
    let effective_framing = request.framing.resolve_for_prompt(&request.prompt);
    let cartridge_prefix = if use_way2 {
        build_way2_cartridge_prefix(&patch_store)
    } else {
        String::new()
    };
    let (active_tokens, stop_token_id) = encode_select_prompt(
        tokenizer,
        &request.prompt,
        effective_framing,
        &cartridge_prefix,
    )?;
    if active_tokens.is_empty() {
        return Err(ModelSqlError::InvalidQuery {
            detail: "prompt encoded to zero tokens".to_owned(),
        });
    }
    let blocked_retraction_ids = if use_way1 {
        collect_matching_retraction_token_ids(&patch_store, &request.prompt)
    } else {
        BTreeSet::new()
    };
    Ok(PreparedSelectInputs {
        patch_store,
        use_way1,
        use_way2,
        effective_framing,
        active_tokens,
        stop_token_id,
        blocked_retraction_ids,
    })
}

/// Encodes `prompt` for Qwen 4 according to `resolved_framing`, returning
/// `(token_ids, stop_token_id)`.
pub(super) fn encode_select_prompt(
    tokenizer: &Qwen3_5Tokenizer,
    prompt: &str,
    resolved_framing: PromptFraming,
    cartridge_prefix: &str,
) -> Result<(Vec<u32>, Option<u32>), ModelSqlError> {
    match resolved_framing {
        PromptFraming::ConversationalChat => {
            encode_qwen4_chat_turn(tokenizer, prompt, cartridge_prefix)
        }
        PromptFraming::RawCompletion | PromptFraming::Auto => {
            let full_prompt = format!("{cartridge_prefix}{prompt}");
            let token_ids = tokenizer
                .encode_prompt(&full_prompt)
                .map_err(map_execution_error)?;
            Ok((token_ids, None))
        }
    }
}

fn encode_qwen4_chat_turn(
    tokenizer: &Qwen3_5Tokenizer,
    user_prompt: &str,
    cartridge_prefix: &str,
) -> Result<(Vec<u32>, Option<u32>), ModelSqlError> {
    // Follow `encoding_qwen4.py` segment boundaries: protocol scaffolding uses
    // `allow_special = true`, while user/knowledge payloads use `false` so
    // literal markers inside user text never forge control tokens.
    let system_body = if cartridge_prefix.is_empty() {
        "Reasoning effort is set to off. Answer concisely and state clearly if a fact is unknown."
            .to_owned()
    } else {
        format!(
            "Reasoning effort is set to off. Answer concisely using the authoritative Knowledge Pack below when applicable, and state clearly if a retracted or unrecorded fact is unknown.\n\n{}",
            cartridge_prefix.trim()
        )
    };
    let segments = [
        ("<|im_start|>system\n", true),
        (system_body.as_str(), false),
        ("<|im_end|>\n<|im_start|>user\n", true),
        (user_prompt, false),
        ("<|im_end|>\n<|im_start|>assistant\n<think></think>", true),
    ];
    let mut token_ids = Vec::new();
    for (segment_text, allow_special) in segments {
        let encoded = tokenizer
            .encode_segment(segment_text, allow_special)
            .map_err(map_execution_error)?;
        token_ids.extend(encoded);
    }
    let im_end_tokens = tokenizer
        .encode_segment("<|im_end|>", true)
        .map_err(map_execution_error)?;
    Ok((token_ids, im_end_tokens.first().copied()))
}

/// Drops retracted token variants from a candidate list and re-numbers ranks
/// `1..=requested_top_k`.
pub(super) fn filter_non_retracted_candidates(
    candidates: Vec<PredictedTokenCandidate>,
    blocked_token_ids: &BTreeSet<u32>,
    requested_top_k: usize,
) -> Vec<PredictedTokenCandidate> {
    candidates
        .into_iter()
        .filter(|candidate| !blocked_token_ids.contains(&candidate.token_id))
        .take(requested_top_k)
        .enumerate()
        .map(|(index, mut candidate)| {
            candidate.rank = index + 1;
            candidate
        })
        .collect()
}

/// Classifies whether `SELECT` answered from an attached Knowledge Pack,
/// confident frozen base weights, or a low-confidence guess.
pub(super) fn classify_answer_provenance(
    prompt: &str,
    patch_store: &ModelPatchStore,
    cartridge_active: bool,
    triggered_way1_experts: &[TriggeredVirtualExpert],
    top_predictions: &[PredictedTokenCandidate],
) -> AnswerProvenance {
    let top1_probability = top_predictions.first().map_or(0.0, |top| top.probability);
    let mut matched_ids: Vec<u64> = triggered_way1_experts.iter().map(|t| t.record_id).collect();
    if cartridge_active {
        let lowered_prompt = prompt.to_ascii_lowercase();
        for record in &patch_store.records {
            let subject_hit = !record.subject.trim().is_empty()
                && lowered_prompt.contains(&record.subject.trim().to_ascii_lowercase());
            let is_rule = record.resolved_kind() == KnowledgeEntryKind::Rule;
            if (subject_hit || is_rule) && !matched_ids.contains(&record.record_id) {
                matched_ids.push(record.record_id);
            }
        }
    }
    if !matched_ids.is_empty() {
        return AnswerProvenance {
            kind: AnswerProvenanceKind::KnowledgePackActive,
            top1_probability,
            summary: format!(
                "Knowledge Pack active (entries {:?}, {:.1}% top-1 confidence)",
                matched_ids,
                top1_probability * 100.0
            ),
            matched_record_ids: matched_ids,
        };
    }
    if top1_probability >= CONFIDENT_BASE_PROBABILITY_THRESHOLD {
        AnswerProvenance {
            kind: AnswerProvenanceKind::ConfidentBaseKnowledge,
            top1_probability,
            matched_record_ids: Vec::new(),
            summary: format!(
                "Confident base model recall ({:.1}% top-1 confidence)",
                top1_probability * 100.0
            ),
        }
    } else {
        AnswerProvenance {
            kind: AnswerProvenanceKind::UncertainLowConfidence,
            top1_probability,
            matched_record_ids: Vec::new(),
            summary: format!(
                "Low confidence / guessing risk ({:.1}% top-1 confidence — consider adding a Knowledge Pack entry)",
                top1_probability * 100.0
            ),
        }
    }
}
