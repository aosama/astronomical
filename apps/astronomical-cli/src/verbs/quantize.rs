//! The `astronomical quantize` verb body (`quantize drafter`).
//!
//! `drafter` is behind the `quantize-drafter` feature because it links MLX and
//! `engine-core` to pack DFlash drafter linears in-process; without the feature
//! it prints how to obtain a build that has it and exits with failure, so the
//! verb is never silently absent from a default binary.

use std::io::Write;

mod quantize_arguments;
#[cfg(feature = "quantize-drafter")]
mod quantize_drafter;

pub use quantize_arguments::{QuantizeCommand, QuantizeDrafterArguments, parse_quantize_command};
#[cfg(feature = "quantize-drafter")]
pub use quantize_drafter::run_quantize_drafter;

/// Failures of the quantize verb.
#[derive(Debug, thiserror::Error)]
pub enum QuantizeError {
    #[error("could not write the quantize report to standard output: {cause}")]
    StdoutUnwritable { cause: String },
    #[error("the machine's physical memory size could not be read: {description}")]
    PhysicalMemoryUnreadable { description: String },
    #[error("the drafter could not be packed: {description}")]
    DrafterPacking { description: String },
    #[error(
        "astronomical quantize drafter is not compiled into this binary; build the CLI with the quantize-drafter feature (cargo build -p astronomical-cli --features quantize-drafter) to pack drafters in-process"
    )]
    DrafterNotCompiledIn,
}

/// Collaborators injected so callers and tests can capture output.
pub struct QuantizeDependencies<'a> {
    pub stdout: &'a mut dyn Write,
    pub stderr: &'a mut dyn Write,
}

/// Runs whichever quantize sub-verb was parsed.
pub fn run_quantize_command(
    quantize_command: &QuantizeCommand,
    dependencies: &mut QuantizeDependencies<'_>,
) -> Result<(), QuantizeError> {
    match quantize_command {
        QuantizeCommand::Drafter(drafter_arguments) => {
            run_quantize_drafter(drafter_arguments, dependencies)
        }
    }
}

/// Without the feature the verb explains how to get a build that has it.
#[cfg(not(feature = "quantize-drafter"))]
pub fn run_quantize_drafter(
    drafter_arguments: &QuantizeDrafterArguments,
    dependencies: &mut QuantizeDependencies<'_>,
) -> Result<(), QuantizeError> {
    let _ = (drafter_arguments, dependencies);
    Err(QuantizeError::DrafterNotCompiledIn)
}

impl QuantizeError {
    /// Named so `map_err` takes a function rather than a closure.
    #[cfg(feature = "quantize-drafter")]
    pub(super) fn stdout_unwritable(write_error: std::io::Error) -> Self {
        Self::StdoutUnwritable {
            cause: write_error.to_string(),
        }
    }
}

// The unit test pins the default build's refusal of `drafter`, so the module
// exists only where that refusal is compiled in.
#[cfg(all(test, not(feature = "quantize-drafter")))]
mod quantize_tests;
