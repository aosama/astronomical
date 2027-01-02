//! Single-process parallel git-hook runners (`xtask-checks hook pre-commit`
//! and `xtask-checks hook pre-push`).
//!
//! Running hooks in one process avoids up to 11 sequential binary startups,
//! computes staged/pushed git paths once, and executes independent pure-file
//! checks concurrently on scoped worker threads before running Cargo-backed
//! clippy checks sequentially.

#[cfg(test)]
mod hooks_tests;
pub(crate) mod pre_commit;
mod pre_push;

use std::path::Path;

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    match arguments.first().map(String::as_str) {
        Some("pre-commit") if arguments.len() == 1 => pre_commit::run(repository_root),
        Some("pre-push") if arguments.len() == 1 => pre_push::run(repository_root),
        _ => Err("usage: xtask-checks hook <pre-commit|pre-push>".to_owned()),
    }
}
