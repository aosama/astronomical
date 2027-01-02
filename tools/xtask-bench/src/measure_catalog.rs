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
//! them replaces the entry's own, to run one of its tests. The same catalog
//! loader and runner also drive `cargo contract` (`verification/contracts.yaml`).

mod measurement_entry;

#[cfg(test)]
mod measure_catalog_tests;
#[cfg(test)]
mod measurement_entry_tests;

#[cfg(test)]
pub(crate) use measure_catalog_tests::assert_catalog_entries_match_existing_tests;

use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

#[cfg(test)]
use measurement_entry::parse_measurement_catalog;
pub(crate) use measurement_entry::{MeasurementEntry, parse_named_catalog};

pub(crate) const CATALOG_PATH: &str = "verification/measurements.yaml";
const USAGE: &str = "usage: cargo xtask measure --list | measure NAME [TEST-RUN ARGUMENT ...]";

pub(crate) struct CatalogCommandSpec {
    pub(crate) catalog_path: &'static str,
    pub(crate) root_key: &'static str,
    pub(crate) singular_noun: &'static str,
    pub(crate) plural_noun: &'static str,
    pub(crate) cargo_verb: &'static str,
    pub(crate) usage: &'static str,
    pub(crate) default_release: bool,
}

const MEASURE_SPEC: CatalogCommandSpec = CatalogCommandSpec {
    catalog_path: CATALOG_PATH,
    root_key: "measurements",
    singular_noun: "measurement",
    plural_noun: "measurements",
    cargo_verb: "measure",
    usage: USAGE,
    default_release: true,
};

pub(crate) fn run(repository_root: &Path, arguments: &[String]) -> ExitCode {
    run_catalog_command(repository_root, arguments, &MEASURE_SPEC)
}

pub(crate) fn run_catalog_command(
    repository_root: &Path,
    arguments: &[String],
    command_spec: &CatalogCommandSpec,
) -> ExitCode {
    let catalog_entries = match load_catalog_entries(repository_root, command_spec) {
        Ok(catalog_entries) => catalog_entries,
        Err(catalog_error) => {
            eprintln!("{catalog_error}");
            return ExitCode::FAILURE;
        }
    };
    match arguments.split_first() {
        Some((list_flag, [])) if list_flag == "--list" => {
            print!("{}", format_catalog_list(&catalog_entries, command_spec));
            ExitCode::SUCCESS
        }
        Some((entry_name, test_run_arguments)) if !entry_name.starts_with('-') => {
            run_catalog_entry(
                repository_root,
                &catalog_entries,
                entry_name,
                test_run_arguments,
                command_spec,
            )
        }
        _ => {
            eprintln!("{}", command_spec.usage);
            ExitCode::from(2)
        }
    }
}

pub(crate) fn load_catalog_entries(
    repository_root: &Path,
    command_spec: &CatalogCommandSpec,
) -> Result<Vec<MeasurementEntry>, String> {
    let catalog_file = repository_root.join(command_spec.catalog_path);
    let catalog_text = std::fs::read_to_string(&catalog_file)
        .map_err(|read_error| format!("could not read {}: {read_error}", catalog_file.display()))?;
    parse_named_catalog(
        &catalog_text,
        command_spec.root_key,
        command_spec.singular_noun,
    )
}

#[cfg(test)]
fn load_measurement_catalog(repository_root: &Path) -> Result<Vec<MeasurementEntry>, String> {
    let catalog_file = repository_root.join(CATALOG_PATH);
    let catalog_text = std::fs::read_to_string(&catalog_file)
        .map_err(|read_error| format!("could not read {}: {read_error}", catalog_file.display()))?;
    parse_measurement_catalog(&catalog_text)
}

pub(crate) fn unknown_catalog_entry_message(
    catalog_entries: &[MeasurementEntry],
    requested_name: &str,
    command_spec: &CatalogCommandSpec,
) -> String {
    let prefix_stripped_name = requested_name
        .strip_prefix("test-")
        .or_else(|| requested_name.strip_prefix("verify-"))
        .or_else(|| requested_name.strip_prefix("measure-"));
    if let Some(suggested_name) = prefix_stripped_name
        && catalog_entries
            .iter()
            .any(|catalog_entry| catalog_entry.name == suggested_name)
    {
        format!(
            "no {} is named {requested_name}; did you mean `cargo {} {suggested_name}`?",
            command_spec.singular_noun, command_spec.cargo_verb
        )
    } else {
        format!(
            "no {} is named {requested_name}; `cargo {} --list` prints them all",
            command_spec.singular_noun, command_spec.cargo_verb
        )
    }
}

fn run_catalog_entry(
    repository_root: &Path,
    catalog_entries: &[MeasurementEntry],
    entry_name: &str,
    extra_test_run_arguments: &[String],
    command_spec: &CatalogCommandSpec,
) -> ExitCode {
    let Some(selected_entry) = catalog_entries
        .iter()
        .find(|catalog_entry| catalog_entry.name == entry_name)
    else {
        eprintln!(
            "{}",
            unknown_catalog_entry_message(catalog_entries, entry_name, command_spec)
        );
        return ExitCode::from(2);
    };
    crate::test_run::run(
        repository_root,
        &selected_entry.test_run_arguments_with_default_release(
            command_spec.default_release,
            extra_test_run_arguments,
        ),
    )
}

/// Every entry by name with its description under it, in the file's order,
/// which keeps related entries together.
pub(crate) fn format_catalog_list(
    catalog_entries: &[MeasurementEntry],
    command_spec: &CatalogCommandSpec,
) -> String {
    let mut list_text = String::new();
    for catalog_entry in catalog_entries {
        let _ = writeln!(
            list_text,
            "{}\n    {}",
            catalog_entry.name, catalog_entry.description
        );
    }
    let _ = writeln!(
        list_text,
        "\n{} {}. Run one with `cargo {} NAME`; arguments after the name go to `cargo xtask test-run`.",
        catalog_entries.len(),
        command_spec.plural_noun,
        command_spec.cargo_verb
    );
    list_text
}

#[cfg(test)]
fn measurement_list(measurement_entries: &[MeasurementEntry]) -> String {
    format_catalog_list(measurement_entries, &MEASURE_SPEC)
}
