//! Wire actions exchanged between the CLI, daemon, and inference worker for Qwen4 N-gram operations.

use serde::{Deserialize, Serialize};

use crate::compiler_types::{CompileBudgetMode, FactCompilerSettings};
use crate::explorer_types::SqlExecutionOutput;
use crate::sql_types::SqlCommand;

/// High-level N-gram database action sent from the CLI (or REST handlers) to `astronomicald`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum NgramDaemonAction {
    ListModels,
    CreateCustomModel {
        custom_model_id: String,
    },
    Describe,
    SelectAll,
    ListShards,
    InspectRow {
        global_row_id: u64,
    },
    ExecuteSql {
        statement: String,
        budget_mode: CompileBudgetMode,
    },
    ProbePhrase {
        phrase: String,
    },
    Ablate {
        question: String,
        max_new_tokens: Option<usize>,
    },
    Ask {
        question: String,
        max_new_tokens: Option<usize>,
        enable_thinking: Option<bool>,
    },
    ContinueRefinements,
}

/// GPU-backed job dispatched from `astronomicald` to `astronomical-inference-worker`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NgramWorkerJob {
    pub model_id: String,
    pub checkpoint_directory: String,
    pub catalog_path: String,
    pub compiler_settings: FactCompilerSettings,
    pub operation: NgramWorkerOperation,
}

/// Specific MLX GPU operation executed inside `astronomical-inference-worker`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum NgramWorkerOperation {
    ExecuteCommand {
        command: SqlCommand,
        budget_mode: CompileBudgetMode,
    },
    ContinueRefinements,
    ProbePhrase {
        phrase: String,
    },
    Ablate {
        question: String,
        max_new_tokens: usize,
    },
    Ask {
        question: String,
        max_new_tokens: usize,
        enable_thinking: bool,
    },
}

impl NgramWorkerOperation {
    /// Returns true when the operation mutates 72-byte SafeTensors rows on disk.
    #[must_use]
    pub const fn requires_writable_checkpoint(&self) -> bool {
        match self {
            Self::ExecuteCommand { command, .. } => matches!(
                command,
                SqlCommand::Insert { .. } | SqlCommand::Update { .. } | SqlCommand::Delete { .. }
            ),
            Self::ContinueRefinements => true,
            Self::ProbePhrase { .. } | Self::Ablate { .. } | Self::Ask { .. } => false,
        }
    }
}

/// Terminal result returned by `astronomical-inference-worker` for an [`NgramWorkerJob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NgramWorkerOutcome {
    pub output: SqlExecutionOutput,
    pub mutated_disk_rows: bool,
}
