//! Pure-Rust wire and domain contracts for Qwen4's Layer-1 PLE N-gram SQL database,
//! `EngramEdit` compilation telemetry, and 360-degree exploration reports.

#![forbid(unsafe_code)]

pub mod compiler_types;
pub mod explorer_types;
pub mod reply_matching;
pub mod row_types;
pub mod sql_types;
pub mod worker_types;

#[cfg(test)]
mod contract_tests;

pub use compiler_types::{
    CompileBudgetMode, EXPRESSION_SUITE_VERSION, ExpressionSuiteProvenance, FactCompileStatus,
    FactCompilerSettings, GeneratedExpressionRecord, LocalityCheckRecord, LocalityRegression,
    OptimizationStepSnapshot, PhrasingSuiteRole, PhrasingVerificationRecord, StoredNgramFact,
    TouchedRowRecord,
};
pub use explorer_types::{
    InferenceReplyReport, NgramAblationReport, NgramDatabaseOverview, NgramModelSlotSummary,
    PhraseXrayReport, PromptTokenTelemetry, SqlExecutionOutput, TokenPhraseXray,
    TokenProbabilityCandidate, VerifiedSelectedFact, XrayHeadSummary,
};
pub use reply_matching::{
    does_reply_satisfy_all_facts, does_reply_satisfy_fact, extract_post_thinking_visible_reply,
};
pub use row_types::{
    HeadNgramHit, InspectedHeadRow, NgramRowCoordinate, QuantizedHeadRowBytes, ShardAtlasEntry,
    TokenNgramTrace,
};
pub use sql_types::{FactInputShape, SqlCommand, WhereClause};
pub use worker_types::{
    DEFAULT_MAX_REFINE_PHRASE_GROUPS, NgramDaemonAction, NgramWorkerJob, NgramWorkerOperation,
    NgramWorkerOutcome, extract_bracketed_progress_percent,
};
