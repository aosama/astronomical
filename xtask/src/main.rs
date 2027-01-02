//! Thin unified CLI facade for `cargo xtask <command>`.
//!
//! All domain implementations live in modular workspace crates under `tools/`
//! (`xtask-support`, `xtask-ci`, `xtask-checks`, `xtask-app`, `xtask-bench`),
//! `crates/tooling/offline-model-tools`, and `scripts/site/` so CI workflows
//! provision only the minimal binary they execute while local developers and
//! skills retain one unified `cargo xtask` entrypoint.

mod command_dispatch;
#[cfg(test)]
mod command_dispatch_tests;

use std::process::ExitCode;

use xtask_support::repository_root::resolve_repository_root;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    command_dispatch::dispatch_xtask_command(arguments, resolve_repository_root)
}
