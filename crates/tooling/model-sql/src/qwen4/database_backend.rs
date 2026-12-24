//! [`ModelDatabaseBackend`] wiring for Qwen 4 (`qwen4_exp` / `qwen4_moe`).

use std::path::Path;

use crate::backend::{ModelDatabaseBackend, ModelSqlError};
use crate::schema::DatabaseSchema;

#[cfg(feature = "direct-mlx")]
use crate::explain::{ExplainAnalyzeOptions, ExplainAnalyzeReport};

/// Qwen 4 MoE database backend supporting disk-only `DESCRIBE SCHEMA` and
/// opt-in GPU `EXPLAIN ANALYZE` + Logit Lens `SELECT`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen4DatabaseBackend;

impl ModelDatabaseBackend for Qwen4DatabaseBackend {
    fn family_name(&self) -> &'static str {
        "qwen4"
    }

    fn describe_schema(&self, model_directory: &Path) -> Result<DatabaseSchema, ModelSqlError> {
        super::schema_inspector::describe_qwen4_schema(model_directory)
    }

    #[cfg(feature = "direct-mlx")]
    fn explain_analyze(
        &self,
        model_directory: &Path,
        options: &ExplainAnalyzeOptions,
    ) -> Result<ExplainAnalyzeReport, ModelSqlError> {
        super::explain_executor::execute_qwen4_explain_analyze(model_directory, options)
    }
}
