//! Fact compilation hyperparameters, step telemetry, and verification state contracts.

use serde::{Deserialize, Serialize};

use crate::sql_types::FactInputShape;

const DEFAULT_OPTIMIZATION_STEPS: usize = 28;
const DEFAULT_FOREGROUND_COMPILE_BUDGET_SECONDS: u64 = 54;
const DEFAULT_LEARNING_RATE: f32 = 0.28;
const DEFAULT_L2_ANCHOR_WEIGHT: f32 = 0.0005;
const DEFAULT_TARGET_PROBABILITY_STOP_THRESHOLD: f32 = 0.91;
const DEFAULT_PROGRESS_REPORT_INTERVAL_SECONDS: u64 = 5;
const DEFAULT_EXPRESSION_GENERATION_ENABLED: bool = true;
const DEFAULT_EXPRESSION_GENERATION_COUNT: usize = 6;
const DEFAULT_GENERATED_SUPERVISED_COUNT: usize = 3;
const DEFAULT_EXPRESSION_GENERATION_MAX_NEW_TOKENS: usize = 96;

const fn default_foreground_compile_budget_seconds() -> u64 {
    DEFAULT_FOREGROUND_COMPILE_BUDGET_SECONDS
}

const fn default_expression_generation_enabled() -> bool {
    DEFAULT_EXPRESSION_GENERATION_ENABLED
}

const fn default_expression_generation_count() -> usize {
    DEFAULT_EXPRESSION_GENERATION_COUNT
}

const fn default_generated_supervised_count() -> usize {
    DEFAULT_GENERATED_SUPERVISED_COUNT
}

const fn default_expression_generation_max_new_tokens() -> usize {
    DEFAULT_EXPRESSION_GENERATION_MAX_NEW_TOKENS
}

/// Controls whether compilation returns at the foreground budget (`~30s`) so interactive UI
/// requests can refine remaining paraphrases asynchronously, or runs until every phrasing finishes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileBudgetMode {
    ForegroundBudgeted,
    #[default]
    RunUntilComplete,
}

/// Hyperparameters for compiling facts into Qwen4's physical N-gram rows.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FactCompilerSettings {
    pub optimization_steps: usize,
    #[serde(default = "default_foreground_compile_budget_seconds")]
    pub foreground_compile_budget_seconds: u64,
    pub learning_rate: f32,
    pub l2_anchor_weight: f32,
    pub target_probability_stop_threshold: f32,
    pub progress_report_interval_seconds: u64,
    /// Samples the model's own paraphrase distribution per fact (`EngramEdit` §3.1 expression
    /// generation) and verifies against held-out rewrites. Compile-time only; runtime inference
    /// stays zero-hint.
    #[serde(default = "default_expression_generation_enabled")]
    pub expression_generation_enabled: bool,
    /// Maximum validated rewrites kept per fact (split supervised / held-out by
    /// `generated_supervised_count`).
    #[serde(default = "default_expression_generation_count")]
    pub expression_generation_count: usize,
    /// How many of the accepted rewrites join the supervised suite; the remainder verify only.
    #[serde(default = "default_generated_supervised_count")]
    pub generated_supervised_count: usize,
    /// Greedy decode budget for one rewrite conversation per fact.
    #[serde(default = "default_expression_generation_max_new_tokens")]
    pub expression_generation_max_new_tokens: usize,
}

impl Default for FactCompilerSettings {
    fn default() -> Self {
        Self {
            optimization_steps: DEFAULT_OPTIMIZATION_STEPS,
            foreground_compile_budget_seconds: DEFAULT_FOREGROUND_COMPILE_BUDGET_SECONDS,
            learning_rate: DEFAULT_LEARNING_RATE,
            l2_anchor_weight: DEFAULT_L2_ANCHOR_WEIGHT,
            target_probability_stop_threshold: DEFAULT_TARGET_PROBABILITY_STOP_THRESHOLD,
            progress_report_interval_seconds: DEFAULT_PROGRESS_REPORT_INTERVAL_SECONDS,
            expression_generation_enabled: DEFAULT_EXPRESSION_GENERATION_ENABLED,
            expression_generation_count: DEFAULT_EXPRESSION_GENERATION_COUNT,
            generated_supervised_count: DEFAULT_GENERATED_SUPERVISED_COUNT,
            expression_generation_max_new_tokens: DEFAULT_EXPRESSION_GENERATION_MAX_NEW_TOKENS,
        }
    }
}

/// Lifecycle state of a physical N-gram fact compilation across its phrasing suite.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactCompileStatus {
    #[default]
    Locked,
    Refining,
}

/// Role a question expression plays in a fact's phrasing suite.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhrasingSuiteRole {
    /// Hand-written template from `build_group_question_templates`; always includes the primary
    /// (Stage-1 teacher) phrasing.
    #[default]
    Template,
    /// Model-generated rewrite supervised by the Stage-1/Stage-2 objectives.
    GeneratedSupervised,
    /// Model-generated rewrite verified only — it measures honest zero-leakage generalization to
    /// paraphrases the optimizer and polish loop never train on.
    GeneratedHeldOut,
}

/// Version tag of the expression-suite generator. Bump whenever the rewrite prompt, validation
/// rules, or the supervised/held-out split change so recorded suites stay reproducible and can
/// be deliberately retired.
pub const EXPRESSION_SUITE_VERSION: &str = "expression-suite-v2";

/// One model-generated question expression recorded under a fact's catalog provenance.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GeneratedExpressionRecord {
    pub question: String,
    pub role: PhrasingSuiteRole,
}

/// Compile-time provenance of a fact's model-generated expression suite. Recorded at commit so
/// background refinement reconstructs the exact expressions the original compile verified
/// (no fresh generation, no drift) and re-verification stays reproducible.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExpressionSuiteProvenance {
    pub suite_version: String,
    pub requested_expressions_per_fact: usize,
    pub max_new_tokens: usize,
    pub generated_expressions: Vec<GeneratedExpressionRecord>,
}

/// Live zero-hint greedy decoding check for one phrasing template of a stored fact.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PhrasingVerificationRecord {
    pub question: String,
    pub reply_text: String,
    pub passed: bool,
    #[serde(default)]
    pub suite_role: PhrasingSuiteRole,
}

/// Telemetry from one optimization step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizationStepSnapshot {
    pub step: usize,
    pub cross_entropy_loss: f32,
    pub mean_target_probability: f32,
    #[serde(default)]
    pub worst_token_probability: f32,
}

/// Summary of one modified SafeTensors shard row written by a fact compilation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TouchedRowRecord {
    pub global_row_id: u64,
    pub shard_index: usize,
    pub shard_local_row: u64,
    pub shard_file_name: String,
    pub weight_file_offset: u64,
    pub pre_insert_sha256: String,
    pub active_sha256: String,
}

/// One previously passing phrasing that a later commit's shared N-gram rows broke.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LocalityRegression {
    /// Catalog fact ID of the previously locked fact whose phrasing regressed.
    pub fact_id: u64,
    /// The stored phrasing question that no longer recalls its fact.
    pub question: String,
}

/// Result of the locality battery run when a phrase group locks (issue #3599 Option D):
/// previously locked facts whose N-gram rows intersect the new commit's rows — the only channel
/// through which one fact's compile can damage another — are re-probed so interference is
/// recorded at commit time instead of surfacing later in chat.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct LocalityCheckRecord {
    /// Catalog fact IDs whose stored phrasings were re-probed after this commit.
    pub probed_fact_ids: Vec<u64>,
    /// Previously passing phrasings that now fail — the interference this commit caused.
    pub regressions: Vec<LocalityRegression>,
    /// False when the battery stopped early (probe error or candidate cap): `regressions`
    /// then covers only the probes that completed.
    pub completed: bool,
}

/// One committed fact stored inside Qwen4's physical N-gram shards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredNgramFact {
    pub id: u64,
    pub fact: FactInputShape,
    pub revision: u32,
    pub target_probability: f32,
    pub compile_elapsed_ms: f64,
    #[serde(default)]
    pub compile_status: FactCompileStatus,
    #[serde(default)]
    pub verified_phrasings: Vec<PhrasingVerificationRecord>,
    /// Model-generated expression suite recorded at compile time; `None` for template-only
    /// compiles and for catalogs written before expression generation landed.
    #[serde(default)]
    pub expression_provenance: Option<ExpressionSuiteProvenance>,
    /// Locality battery result recorded when this fact's group locked; `None` for facts locked
    /// before the battery landed and for groups that never locked.
    #[serde(default)]
    pub locality_check: Option<LocalityCheckRecord>,
    /// Number of targeted refinement passes completed while this fact remained in `Refining`,
    /// used to order pending groups fairly so unpolished facts are never starved.
    #[serde(default)]
    pub polish_attempts: u32,
    pub touched_rows: Vec<TouchedRowRecord>,
    pub step_history: Vec<OptimizationStepSnapshot>,
}

/// Checks whether a live greedy model reply contains `required_answer_value` after normalizing
/// case, optional grammatical commas, and ASCII whitespace (preserving periods, digits, and words).
#[must_use]
pub fn does_reply_satisfy_fact(reply_text: &str, required_answer_value: &str) -> bool {
    let normalized_reply = normalize_verification_text(reply_text);
    let normalized_expected = normalize_verification_text(required_answer_value);
    !normalized_expected.is_empty() && normalized_reply.contains(&normalized_expected)
}

/// Checks whether `reply_text` contains every value in `required_answer_values`.
#[must_use]
pub fn does_reply_satisfy_all_facts(reply_text: &str, required_answer_values: &[String]) -> bool {
    !required_answer_values.is_empty()
        && required_answer_values
            .iter()
            .all(|required_value| does_reply_satisfy_fact(reply_text, required_value))
}

/// Extracts the visible assistant reply strictly following a closing `</think>` tag when generation
/// opened inside a thinking channel; returns `None` if `</think>` was never closed.
#[must_use]
pub fn extract_post_thinking_visible_reply(raw_reply_text: &str) -> Option<&str> {
    raw_reply_text
        .split_once("</think>")
        .map(|(_, visible_tail)| visible_tail.trim())
        .filter(|visible_tail| !visible_tail.is_empty())
}

fn normalize_verification_text(raw_text: &str) -> String {
    raw_text
        .replace(',', " ")
        .split_whitespace()
        .filter_map(|word| {
            if word == "*" {
                return Some("*".to_owned());
            }
            let cleaned: String = word.chars().filter(|&ch| ch != '*' && ch != '`').collect();
            (!cleaned.is_empty()).then_some(cleaned)
        })
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}
