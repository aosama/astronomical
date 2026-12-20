//! Command-line mode selection for `astronomical-inference-worker`.
//!
//! By default the worker speaks framed IPC over stdin/stdout. Passing
//! `--prewarm-neural-engine <model_directory>` runs a one-shot Core ML / Apple
//! Neural Engine pre-specialization pass inside the same app-bundle executable
//! identity so `coreml_model_cache` is shared with the serving worker.

use std::ffi::OsString;
use std::path::PathBuf;

use thiserror::Error;

/// CLI flag instructing the worker binary to pre-specialize a pure-ANE model
/// bundle and exit without starting the IPC loop or allocating GPU memory.
///
/// Must stay identical to `PREWARM_NEURAL_ENGINE_FLAG` in
/// `apps/daemon/src/library/neural_engine_prewarm/coordinator.rs`.
pub const PREWARM_NEURAL_ENGINE_FLAG: &str = "--prewarm-neural-engine";

/// Execution mode selected by process arguments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WorkerExecutionMode {
    ServeIpc,
    PrewarmNeuralEngine { model_directory: PathBuf },
}

/// Why the worker binary rejected its command-line arguments.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum WorkerArgumentError {
    #[error("{PREWARM_NEURAL_ENGINE_FLAG} requires a non-empty model directory path")]
    MissingPrewarmModelDirectory,
    #[error("unexpected worker argument: {argument}")]
    UnexpectedArgument { argument: String },
}

impl WorkerExecutionMode {
    /// Parses process arguments (including `argv[0]`).
    pub fn parse<Args>(raw_arguments: Args) -> Result<Self, WorkerArgumentError>
    where
        Args: IntoIterator<Item = OsString>,
    {
        let mut arguments = raw_arguments.into_iter().skip(1);
        let Some(first_argument) = arguments.next() else {
            return Ok(Self::ServeIpc);
        };
        if first_argument != PREWARM_NEURAL_ENGINE_FLAG {
            return Err(WorkerArgumentError::UnexpectedArgument {
                argument: first_argument.to_string_lossy().into_owned(),
            });
        }
        let Some(model_directory_argument) = arguments.next() else {
            return Err(WorkerArgumentError::MissingPrewarmModelDirectory);
        };
        if model_directory_argument.is_empty() {
            return Err(WorkerArgumentError::MissingPrewarmModelDirectory);
        }
        if let Some(extra_argument) = arguments.next() {
            return Err(WorkerArgumentError::UnexpectedArgument {
                argument: extra_argument.to_string_lossy().into_owned(),
            });
        }
        Ok(Self::PrewarmNeuralEngine {
            model_directory: PathBuf::from(model_directory_argument),
        })
    }
}

#[cfg(test)]
#[path = "worker_arguments_tests.rs"]
mod tests;
