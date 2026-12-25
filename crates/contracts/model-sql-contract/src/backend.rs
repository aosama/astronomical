//! Model-agnostic backend contract for SQL schema introspection, diagnostic
//! query-plan profiling, and Dual-Engine transactional DML (`#3451`).
//!
//! Implementing this trait per sparse MoE family (`Qwen 4` today, `Ergo` or
//! future MoE architectures next) keeps CLI dispatch, DDL rendering, `EXPLAIN`
//! formatting, and `.patch.json` management decoupled from family internals.

use std::path::Path;

use crate::dml::{MutationOutcome, MutationRequest, SelectReport, SelectRequest};
use crate::error::ModelSqlError;
use crate::explain::{ExplainAnalyzeOptions, ExplainAnalyzeReport};
use crate::schema::DatabaseSchema;
use crate::verification::{KnowledgeVerificationReport, VerificationRequest};

/// Shared contract implemented by each supported sparse MoE model family.
pub trait ModelDatabaseBackend {
    /// Human-readable family name (for example `"qwen4"`).
    fn family_name(&self) -> &'static str;

    /// Inspects checkpoint configuration and SafeTensors headers on disk
    /// without touching the GPU, emitting the four-tier [`DatabaseSchema`].
    fn describe_schema(&self, model_directory: &Path) -> Result<DatabaseSchema, ModelSqlError>;

    /// Executes an opt-in diagnostic pass for `options` on the GPU and returns
    /// the Postgres-style [`ExplainAnalyzeReport`].
    fn explain_analyze(
        &self,
        model_directory: &Path,
        options: &ExplainAnalyzeOptions,
    ) -> Result<ExplainAnalyzeReport, ModelSqlError>;

    /// Compiles and persists an `INSERT`, `UPDATE`, or Tombstone `DELETE`
    /// record into `patch_path` without mutating frozen checkpoint weights.
    fn execute_mutation(
        &self,
        model_directory: &Path,
        patch_path: &Path,
        request: &MutationRequest,
    ) -> Result<MutationOutcome, ModelSqlError>;

    /// Runs `SELECT` over the checkpoint with optional Way 1 Virtual 257th
    /// Expert steering and/or Way 2 State Cartridge prefix materialization.
    fn execute_select(
        &self,
        model_directory: &Path,
        patch_path: Option<&Path>,
        request: &SelectRequest,
    ) -> Result<SelectReport, ModelSqlError>;

    /// Executes the automated 4-Check Knowledge Pack verification suite
    /// (Direct Recall, Conversational Paraphrase, Multi-Hop/Boundary, and
    /// Zero-Ripple Canary) against `patch_path`.
    fn verify_knowledge_pack(
        &self,
        model_directory: &Path,
        patch_path: &Path,
        request: &VerificationRequest,
    ) -> Result<KnowledgeVerificationReport, ModelSqlError>;
}
