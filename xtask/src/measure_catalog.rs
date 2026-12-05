//! `cargo xtask measure --list | NAME [TEST-RUN ARGUMENT ...]` (aliased as
//! `cargo measure`): the measurements a contributor can run, read from
//! `verification/measurements.yaml`.
//!
//! Each measurement used to be an alias in `.cargo/config.toml` that repeated
//! the whole `test-run` invocation and carried its documentation as comments,
//! which is how that file grew past 1,500 lines. Here an entry states only
//! what differs, the shared invocation is built in one place
//! (`measurement_entry::test_run_arguments`), and `--list` answers "what can
//! I measure?" without anyone reading a configuration file.
//!
//! Arguments after the name go to `cargo xtask test-run` unchanged, which is
//! how a measurement is given `--configuration PATH`; a `--filter` among
//! them replaces the entry's own, to run one of its tests.

mod measurement_entry;

#[cfg(test)]
mod measure_catalog_tests;
#[cfg(test)]
mod measurement_entry_tests;

use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

use measurement_entry::{MeasurementEntry, parse_measurement_catalog};

pub(crate) const CATALOG_PATH: &str = "verification/measurements.yaml";
const USAGE: &str = "usage: cargo xtask measure --list | measure NAME [TEST-RUN ARGUMENT ...]";

pub(crate) fn run(repository_root: &Path, arguments: &[String]) -> ExitCode {
    let measurement_entries = match load_measurement_catalog(repository_root) {
        Ok(measurement_entries) => measurement_entries,
        Err(catalog_error) => {
            eprintln!("{catalog_error}");
            return ExitCode::FAILURE;
        }
    };
    match arguments.split_first() {
        Some((list_flag, [])) if list_flag == "--list" => {
            print!("{}", measurement_list(&measurement_entries));
            ExitCode::SUCCESS
        }
        Some((measurement_name, test_run_arguments)) if !measurement_name.starts_with('-') => {
            run_measurement(
                repository_root,
                &measurement_entries,
                measurement_name,
                test_run_arguments,
            )
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn load_measurement_catalog(repository_root: &Path) -> Result<Vec<MeasurementEntry>, String> {
    let catalog_file = repository_root.join(CATALOG_PATH);
    let catalog_text = std::fs::read_to_string(&catalog_file)
        .map_err(|read_error| format!("could not read {}: {read_error}", catalog_file.display()))?;
    parse_measurement_catalog(&catalog_text)
}

fn run_measurement(
    repository_root: &Path,
    measurement_entries: &[MeasurementEntry],
    measurement_name: &str,
    extra_test_run_arguments: &[String],
) -> ExitCode {
    let Some(measurement_entry) = measurement_entries
        .iter()
        .find(|measurement_entry| measurement_entry.name == measurement_name)
    else {
        eprintln!(
            "no measurement is named {measurement_name}; `cargo measure --list` prints them all"
        );
        return ExitCode::from(2);
    };
    crate::test_run::run(
        repository_root,
        &measurement_entry.test_run_arguments(extra_test_run_arguments),
    )
}

/// Every measurement by name with what it measures under it, in the file's
/// order, which keeps related measurements together.
fn measurement_list(measurement_entries: &[MeasurementEntry]) -> String {
    let mut list_text = String::new();
    for measurement_entry in measurement_entries {
        let _ = writeln!(
            list_text,
            "{}\n    {}",
            measurement_entry.name, measurement_entry.description
        );
    }
    let _ = writeln!(
        list_text,
        "\n{} measurements. Run one with `cargo measure NAME`; arguments after the name go to `cargo xtask test-run`.",
        measurement_entries.len()
    );
    list_text
}
