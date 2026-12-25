//! Typed request and report structs for Knowledge Pack mutations and
//! conversational/completion `SELECT` queries (`#3451`, `#3516`, `#3517`).

use serde::{Deserialize, Serialize};

use crate::explain::PredictedTokenCandidate;
use crate::patch::{
    ConflictResolution, ExecutionMode, KnowledgeEntryKind, PatchOperation, RelationCardinality,
};

/// How `SELECT` frames the user's query tokens before feeding the model.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptFraming {
    /// Uses the model's chat template for conversational questions (ending in
    /// `?` or starting with an interrogative word) and raw completion for stems
    /// such as `"The capital of France is"`.
    #[default]
    Auto,
    /// Always wraps the query in the model's native chat template with thinking
    /// disabled for direct answers.
    ConversationalChat,
    /// Sends the literal prompt tokens with no chat wrapper.
    RawCompletion,
}

impl PromptFraming {
    /// Resolves `Auto` against `prompt` into a concrete framing mode.
    #[must_use]
    pub fn resolve_for_prompt(self, prompt: &str) -> Self {
        match self {
            Self::ConversationalChat | Self::RawCompletion => self,
            Self::Auto => {
                let trimmed = prompt.trim();
                let lowered = trimmed.to_ascii_lowercase();
                let starts_interrogative = [
                    "who ", "what ", "where ", "when ", "why ", "how ", "which ", "is ", "are ",
                    "can ", "does ", "do ", "did ", "tell me ",
                ]
                .iter()
                .any(|prefix| lowered.starts_with(prefix));
                if trimmed.ends_with('?') || starts_interrogative {
                    Self::ConversationalChat
                } else {
                    Self::RawCompletion
                }
            }
        }
    }
}

/// High-level provenance & confidence classification shown in `Ask & Inspect`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerProvenanceKind {
    /// Answered with an active Knowledge Pack entry (reflex override or
    /// matching session-cartridge fact/rule/retraction).
    KnowledgePackActive,
    /// Answered from high-confidence frozen checkpoint weights.
    ConfidentBaseKnowledge,
    /// Flat / high-entropy next-token distribution — high risk of guessing.
    UncertainLowConfidence,
}

/// Structured provenance summary attached to every [`SelectReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnswerProvenance {
    pub kind: AnswerProvenanceKind,
    pub top1_probability: f32,
    pub matched_record_ids: Vec<u64>,
    pub summary: String,
}

/// Request payload for committing a Knowledge Pack entry (`.patch.json`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MutationRequest {
    pub subject: String,
    pub relation: String,
    pub object_text: String,
    pub cardinality: RelationCardinality,
    pub conflict_resolution: ConflictResolution,
    pub operation: PatchOperation,
    pub target_layer: usize,
    pub memory_limit_binary_gb: u64,
    #[serde(default)]
    pub entry_kind: Option<KnowledgeEntryKind>,
}

impl MutationRequest {
    /// Resolves the effective user-facing [`KnowledgeEntryKind`].
    #[must_use]
    pub const fn resolved_kind(&self) -> KnowledgeEntryKind {
        KnowledgeEntryKind::resolve(self.entry_kind, self.cardinality, &self.operation)
    }
}

/// Summary returned after committing one Knowledge Pack entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MutationOutcome {
    pub record_id: u64,
    #[serde(default)]
    pub entry_kind: KnowledgeEntryKind,
    pub operation_verb: String,
    pub cardinality: RelationCardinality,
    pub target_layer: usize,
    pub alpha: f32,
    pub beta: f32,
    pub way2_statement: String,
    pub base_top_prediction: Option<PredictedTokenCandidate>,
}

/// Request payload for `SELECT` / `Ask & Inspect`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelectRequest {
    pub prompt: String,
    pub mode: ExecutionMode,
    #[serde(default)]
    pub framing: PromptFraming,
    pub top_k_tokens: usize,
    pub generate_tokens: usize,
    pub memory_limit_binary_gb: u64,
}

/// Telemetry of one late-layer reflex override firing during `SELECT`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggeredVirtualExpert {
    pub record_id: u64,
    pub layer_index: usize,
    pub cosine_score: f32,
    pub gate_strength: f32,
}

/// Complete output of `model-sql select`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectReport {
    pub model_name: String,
    pub mode: ExecutionMode,
    #[serde(default)]
    pub effective_framing: PromptFraming,
    pub prompt: String,
    pub way2_prefix_applied: bool,
    pub triggered_way1_experts: Vec<TriggeredVirtualExpert>,
    #[serde(default)]
    pub provenance: Option<AnswerProvenance>,
    pub top_predictions: Vec<PredictedTokenCandidate>,
    pub generated_continuation: String,
}
