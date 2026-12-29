//! Telemetry, 360-degree X-ray, causal ablation, and SQL execution output contracts.

use serde::{Deserialize, Serialize};

use crate::compiler_types::{FactCompileStatus, StoredNgramFact};
use crate::row_types::{HeadNgramHit, InspectedHeadRow, ShardAtlasEntry};

/// Summary of one installed Qwen4 model (either a read-only base checkpoint or a user-named custom N-gram model).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NgramModelSlotSummary {
    pub model_id: String,
    pub model_directory: String,
    pub catalog_path: String,
    pub is_custom_ngram_model: bool,
    pub base_model_id: Option<String>,
    pub active_fact_count: usize,
    pub modified_row_count: usize,
}

/// Physical schema and footprint summary of Qwen4's Layer-1 N-gram store.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NgramDatabaseOverview {
    pub model_id: String,
    pub ngram_layer_index: usize,
    pub model_directory: String,
    pub ngram_size: u32,
    pub catalog_path: String,
    pub head_count: u32,
    pub is_custom_ngram_model: bool,
    pub heads_per_order: u32,
    pub base_model_id: Option<String>,
    pub embedding_width: u32,
    pub head_row_width: usize,
    pub shard_count: usize,
    pub total_padded_rows: u64,
    pub total_unpadded_rows: u64,
    pub row_stride_bytes: usize,
    pub ssd_ngram_bytes: u64,
    pub resident_language_bytes: u64,
    pub head_prime_moduli: Vec<u64>,
    pub hash_multipliers: Vec<u64>,
    pub active_fact_count: usize,
    pub modified_row_count: usize,
    pub gpu_weights_loaded: bool,
}

/// Selected fact verified live against the current `.safetensors` N-gram shards on storage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifiedSelectedFact {
    pub stored: StoredNgramFact,
    pub all_disk_rows_intact: bool,
    pub live_mean_row_l2_norm: f32,
    /// Number of `touched_rows` whose live `.safetensors` digest differs from `active_sha256`.
    #[serde(default)]
    pub overwritten_row_count: usize,
    /// Sorted active sibling fact IDs that overwrote or share physical `global_row_id`s with this fact.
    #[serde(default)]
    pub colliding_fact_ids: Vec<u64>,
}

/// Top-K vocabulary candidate with decoded text and softmax probability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenProbabilityCandidate {
    pub token_id: u32,
    pub token_text: String,
    pub logit: f32,
    pub probability: f32,
}

/// Prompt token annotated with its Layer-1 4-lane relevance gates and edited N-gram row hits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromptTokenTelemetry {
    pub position: usize,
    pub token_id: u32,
    pub token_text: String,
    pub touched_modified_rows: Vec<u64>,
    pub lane_gates: [f32; 4],
}

/// Transparent report of a zero-hint Qwen4 inference pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceReplyReport {
    pub user_question: String,
    pub raw_wire_prompt: String,
    pub reply_text: String,
    pub generated_token_ids: Vec<u32>,
    pub stopped_on_eos: bool,
    pub prompt_token_count: usize,
    pub decode_tokens_per_second: f32,
    pub total_elapsed_ms: f64,
    pub first_token_top_candidates: Vec<TokenProbabilityCandidate>,
    pub prompt_telemetry: Vec<PromptTokenTelemetry>,
}

/// Per-head physical inspection summary for one token's N-gram lookup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct XrayHeadSummary {
    pub hit: HeadNgramHit,
    pub shard_file_name: String,
    pub weight_file_offset: u64,
    pub l2_norm: f32,
    pub min_value: f32,
    pub max_value: f32,
    pub is_modified: bool,
}

/// Complete 360-degree Layer-1 N-gram X-Ray for one token inside an explored phrase.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenPhraseXray {
    pub token_position: usize,
    pub token_id: u32,
    pub token_text: String,
    pub bigram_text: String,
    pub trigram_text: String,
    pub combined_embedding_l2_norm: f32,
    pub value_projection_l2_norm: f32,
    pub lane_gates: [f32; 4],
    pub top_lexical_projections: Vec<TokenProbabilityCandidate>,
    pub heads: Vec<XrayHeadSummary>,
}

/// Full 360-degree X-Ray report across every token of an explored phrase.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhraseXrayReport {
    pub phrase: String,
    pub tokens: Vec<TokenPhraseXray>,
}

/// Side-by-side With-Ngram vs. N-Gram-Ablated inference comparison proving N-gram fact contribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NgramAblationReport {
    pub question: String,
    pub with_ngram: InferenceReplyReport,
    pub ablated_ngram: InferenceReplyReport,
}

/// Structured result of executing any SQL or N-gram inspection command.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SqlExecutionOutput {
    Models {
        models: Vec<NgramModelSlotSummary>,
    },
    Overview(Box<NgramDatabaseOverview>),
    Selected {
        facts: Vec<VerifiedSelectedFact>,
    },
    Shards {
        shards: Vec<ShardAtlasEntry>,
    },
    InspectedRow(Box<InspectedHeadRow>),
    Mutated {
        verb: String,
        affected_facts: Vec<StoredNgramFact>,
        restored_row_count: usize,
        compile_status: FactCompileStatus,
        status_message: String,
    },
    PhraseProbe(PhraseXrayReport),
    Ablation(Box<NgramAblationReport>),
    InferenceReply(Box<InferenceReplyReport>),
    Refined {
        refined_phrase_groups: usize,
        #[serde(default)]
        remaining_pending_groups: usize,
    },
    CustomModelCreated(Box<NgramModelSlotSummary>),
}
