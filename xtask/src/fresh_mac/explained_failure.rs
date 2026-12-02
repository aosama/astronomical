//! Says what was being done when a step failed, without a closure at every
//! call site.

use std::fmt::Display;

/// `outcome` unchanged on success; on failure, `what_failed` followed by the
/// underlying error.
pub(crate) fn explain_failure<T, E: Display>(
    outcome: Result<T, E>,
    what_failed: &str,
) -> Result<T, String> {
    match outcome {
        Ok(value) => Ok(value),
        Err(underlying_error) => Err(format!("{what_failed}: {underlying_error}")),
    }
}

#[cfg(test)]
#[path = "explained_failure_tests.rs"]
mod explained_failure_tests;
