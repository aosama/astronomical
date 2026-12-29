//! Wire actions exchanged between the CLI, daemon, and inference worker for Qwen4 N-gram operations.

use serde::{Deserialize, Serialize};

use crate::compiler_types::{CompileBudgetMode, FactCompilerSettings};
use crate::explorer_types::SqlExecutionOutput;
use crate::sql_types::SqlCommand;

/// Safe default cap on pending phrase groups processed per unbounded `refine` invocation so
/// a large backlog cannot silently monopolize the GPU for hours unless `--limit` or `--all` is requested.
pub const DEFAULT_MAX_REFINE_PHRASE_GROUPS: usize = 3;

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
    ContinueRefinements {
        #[serde(default)]
        fact_id: Option<u64>,
        #[serde(default)]
        max_phrase_groups: Option<usize>,
    },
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
    ContinueRefinements {
        #[serde(default)]
        fact_id: Option<u64>,
        #[serde(default)]
        max_phrase_groups: Option<usize>,
    },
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
            Self::ContinueRefinements { .. } => true,
            Self::ProbePhrase { .. } | Self::Ablate { .. } | Self::Ask { .. } => false,
        }
    }

    /// Plain-English label surfaced on `/v1/status`, Observatory, and the macOS menu bar while
    /// this GPU job holds the inference worker.
    #[must_use]
    pub const fn status_operation_label(&self) -> &'static str {
        match self {
            Self::ExecuteCommand { command, .. } => match command {
                SqlCommand::Insert { .. } => "Teaching N-gram fact",
                SqlCommand::Update { .. } => "Updating N-gram fact",
                SqlCommand::Delete { .. } => "Recompiling N-gram rows",
                SqlCommand::ProbePhrase { .. } => "Inspecting N-gram phrase",
                SqlCommand::AskModel { .. } => "Testing N-gram recall",
                SqlCommand::DescribeNgram | SqlCommand::Select { .. } => "Inspecting N-gram memory",
            },
            Self::ContinueRefinements { .. } => "Refining N-gram facts",
            Self::ProbePhrase { .. } => "Inspecting N-gram phrase",
            Self::Ablate { .. } => "Comparing N-gram memory",
            Self::Ask { .. } => "Testing N-gram recall",
        }
    }
}

/// Extracts an optional `0..=100` percentage from a bracketed worker progress header
/// such as `[compile 50% 4bit-STE]` or `[shards 75%]`.
#[must_use]
pub fn extract_bracketed_progress_percent(progress_line: &str) -> Option<u8> {
    let bracket_end = progress_line.strip_prefix('[')?.find(']')?;
    let header = &progress_line[1..=bracket_end];
    let pct_pos = header.find('%')?;
    let digits: String = header[..pct_pos]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    digits.parse::<u8>().ok().map(|value| value.min(100))
}

/// Terminal result returned by `astronomical-inference-worker` for an [`NgramWorkerJob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NgramWorkerOutcome {
    pub output: SqlExecutionOutput,
    pub mutated_disk_rows: bool,
}
