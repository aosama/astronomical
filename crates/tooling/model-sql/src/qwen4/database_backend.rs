//! [`ModelDatabaseBackend`] wiring for Qwen 4 (`qwen4_exp` / `qwen4_moe`).

use std::path::Path;

use model_sql_contract::dml::{MutationOutcome, MutationRequest, SelectReport, SelectRequest};
use model_sql_contract::explain::{ExplainAnalyzeOptions, ExplainAnalyzeReport};
use model_sql_contract::schema::DatabaseSchema;
use model_sql_contract::verification::{KnowledgeVerificationReport, VerificationRequest};
use model_sql_contract::{ModelDatabaseBackend, ModelSqlError};

/// Qwen 4 MoE database backend supporting disk-only `DESCRIBE SCHEMA` and
/// opt-in GPU `EXPLAIN ANALYZE` + Dual-Engine transactional DML.
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4DatabaseBackend;

impl ModelDatabaseBackend for Qwen4DatabaseBackend {
    fn family_name(&self) -> &'static str {
        "qwen4"
    }

    fn describe_schema(&self, model_directory: &Path) -> Result<DatabaseSchema, ModelSqlError> {
        super::schema_inspector::describe_qwen4_schema(model_directory)
    }

    fn explain_analyze(
        &self,
        model_directory: &Path,
        options: &ExplainAnalyzeOptions,
    ) -> Result<ExplainAnalyzeReport, ModelSqlError> {
        execute_explain_impl(model_directory, options)
    }

    fn execute_mutation(
        &self,
        model_directory: &Path,
        patch_path: &Path,
        request: &MutationRequest,
    ) -> Result<MutationOutcome, ModelSqlError> {
        execute_mutation_impl(model_directory, patch_path, request)
    }

    fn execute_select(
        &self,
        model_directory: &Path,
        patch_path: Option<&Path>,
        request: &SelectRequest,
    ) -> Result<SelectReport, ModelSqlError> {
        execute_select_impl(model_directory, patch_path, request)
    }

    fn verify_knowledge_pack(
        &self,
        model_directory: &Path,
        patch_path: &Path,
        request: &VerificationRequest,
    ) -> Result<KnowledgeVerificationReport, ModelSqlError> {
        verify_pack_impl(model_directory, patch_path, request)
    }
}

#[cfg(feature = "direct-mlx")]
fn execute_explain_impl(
    model_directory: &Path,
    options: &ExplainAnalyzeOptions,
) -> Result<ExplainAnalyzeReport, ModelSqlError> {
    super::explain_executor::execute_qwen4_explain_analyze(model_directory, options)
}

#[cfg(not(feature = "direct-mlx"))]
fn execute_explain_impl(
    _model_directory: &Path,
    _options: &ExplainAnalyzeOptions,
) -> Result<ExplainAnalyzeReport, ModelSqlError> {
    Err(direct_mlx_required_error("explain"))
}

#[cfg(feature = "direct-mlx")]
fn execute_mutation_impl(
    model_directory: &Path,
    patch_path: &Path,
    request: &MutationRequest,
) -> Result<MutationOutcome, ModelSqlError> {
    super::patch_executor::execute_qwen4_mutation(model_directory, patch_path, request)
}

#[cfg(not(feature = "direct-mlx"))]
fn execute_mutation_impl(
    _model_directory: &Path,
    _patch_path: &Path,
    _request: &MutationRequest,
) -> Result<MutationOutcome, ModelSqlError> {
    Err(direct_mlx_required_error("insert/update/delete"))
}

#[cfg(feature = "direct-mlx")]
fn execute_select_impl(
    model_directory: &Path,
    patch_path: Option<&Path>,
    request: &SelectRequest,
) -> Result<SelectReport, ModelSqlError> {
    super::patch_executor::execute_qwen4_select(model_directory, patch_path, request)
}

#[cfg(not(feature = "direct-mlx"))]
fn execute_select_impl(
    _model_directory: &Path,
    _patch_path: Option<&Path>,
    _request: &SelectRequest,
) -> Result<SelectReport, ModelSqlError> {
    Err(direct_mlx_required_error("select"))
}

#[cfg(feature = "direct-mlx")]
fn verify_pack_impl(
    model_directory: &Path,
    patch_path: &Path,
    request: &VerificationRequest,
) -> Result<KnowledgeVerificationReport, ModelSqlError> {
    super::patch_verifier::execute_qwen4_verification(model_directory, patch_path, request)
}

#[cfg(not(feature = "direct-mlx"))]
fn verify_pack_impl(
    _model_directory: &Path,
    _patch_path: &Path,
    _request: &VerificationRequest,
) -> Result<KnowledgeVerificationReport, ModelSqlError> {
    Err(direct_mlx_required_error("verify"))
}

#[cfg(not(feature = "direct-mlx"))]
fn direct_mlx_required_error(verb: &str) -> ModelSqlError {
    ModelSqlError::Execution {
        detail: format!(
            "`model-sql {verb}` requires `--features direct-mlx` (`cargo run -p model-sql --features direct-mlx -- {verb} ...` or `cargo xtask model-sql {verb} ...`)"
        ),
    }
}
