//! Data structures for the 4-Check Knowledge Pack verification scorecard
//! (`#3516` / `#3518`).

use serde::{Deserialize, Serialize};

/// Category of an automated Knowledge Pack verification check.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationCheckKind {
    /// Checks Before vs. After answer on the direct prompt.
    DirectRecall,
    /// Probes natural chat-templated conversational phrasing.
    ConversationalParaphrase,
    /// Checks multi-hop/collection completeness, rule application, or
    /// negative/formatting boundary safety.
    MultiHopOrBoundary,
    /// Confirms unrelated canary prompts receive `0.0000` reflex perturbation
    /// and preserve their baseline answers.
    ZeroRippleCanary,
}

impl VerificationCheckKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectRecall => "1. Direct Recall",
            Self::ConversationalParaphrase => "2. Conversational Paraphrase",
            Self::MultiHopOrBoundary => "3. Multi-Hop / Boundary Check",
            Self::ZeroRippleCanary => "4. Zero-Ripple Canary",
        }
    }
}

/// Request parameters for running a Knowledge Pack verification suite.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VerificationRequest {
    pub focus_record_id: Option<u64>,
    pub generate_tokens: usize,
    pub memory_limit_binary_gb: u64,
}

/// Default token budget per verification probe so conversational answers finish
/// a complete sentence without truncating mid-preamble.
pub const DEFAULT_VERIFY_GENERATE_TOKENS: usize = 48;

/// Default memory ceiling (in binary GB, `2^30` bytes) for offline CLI verification.
pub const DEFAULT_VERIFY_MEMORY_LIMIT_BINARY_GB: u64 = 28;

impl Default for VerificationRequest {
    fn default() -> Self {
        Self {
            focus_record_id: None,
            generate_tokens: DEFAULT_VERIFY_GENERATE_TOKENS,
            memory_limit_binary_gb: DEFAULT_VERIFY_MEMORY_LIMIT_BINARY_GB,
        }
    }
}

/// One planned verification probe generated from a `ModelPatchStore`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VerificationCheckCase {
    pub record_id: Option<u64>,
    pub kind: VerificationCheckKind,
    pub title: String,
    pub prompt: String,
    pub expected_substrings: Vec<String>,
    pub forbidden_substrings: Vec<String>,
    pub collect_unpatched_baseline: bool,
}

/// Evaluated pass/fail outcome of one [`VerificationCheckCase`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerificationCheckResult {
    pub case: VerificationCheckCase,
    pub passed: bool,
    pub baseline_answer: Option<String>,
    pub patched_answer: String,
    pub patched_top1_probability: f32,
    pub reflex_perturbation: f32,
    pub detail: String,
}

/// Complete 4-Check Verification Scorecard for a Knowledge Pack or single entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeVerificationReport {
    pub model_name: String,
    pub total_checks: usize,
    pub passed_checks: usize,
    pub all_passed: bool,
    pub checks: Vec<VerificationCheckResult>,
}
