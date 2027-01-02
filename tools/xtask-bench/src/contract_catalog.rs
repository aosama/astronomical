//! `cargo xtask contract --list | NAME [TEST-RUN ARGUMENT ...]` (aliased as
//! `cargo contract`): single-case hardware, model, and parity acceptance
//! contracts read from `verification/contracts.yaml` (issue #2963).
//!
//! Each contract used to be a `test-*` or `verify-*` alias in
//! `.cargo/config.toml` repeating `run -p xtask -- test-run ... --filter NAME`.
//! Keeping them in `verification/contracts.yaml` leaves `.cargo/config.toml`
//! focused on daily commands, CI lanes, and catalog entry points while making
//! every contract listable via `cargo contract --list` and verified against
//! existing workspace test sources on every `xtask` test run.

use std::path::Path;
use std::process::ExitCode;

use crate::measure_catalog::{CatalogCommandSpec, run_catalog_command};

pub(crate) const CATALOG_PATH: &str = "verification/contracts.yaml";
const USAGE: &str = "usage: cargo xtask contract --list | contract NAME [TEST-RUN ARGUMENT ...]";

pub(crate) const CONTRACT_SPEC: CatalogCommandSpec = CatalogCommandSpec {
    catalog_path: CATALOG_PATH,
    root_key: "contracts",
    singular_noun: "contract",
    plural_noun: "contracts",
    cargo_verb: "contract",
    usage: USAGE,
    default_release: false,
};

pub(crate) fn run(repository_root: &Path, arguments: &[String]) -> ExitCode {
    run_catalog_command(repository_root, arguments, &CONTRACT_SPEC)
}
