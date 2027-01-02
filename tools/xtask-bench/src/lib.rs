//! Hardware contract/measurement catalogs, typed test-run orchestration,
//! reference-set speed measurements, release speed ledgers, small-Mac memory
//! matrix, and usage reporting (`xtask-bench`).

pub mod contract_catalog;
#[cfg(test)]
mod contract_catalog_tests;
pub mod measure_catalog;
pub mod measure_speed;
pub mod release_speed;
pub mod small_mac_matrix;
#[cfg(test)]
#[path = "small_mac_matrix/small_mac_matrix_tests.rs"]
mod small_mac_matrix_tests;
pub mod test_run;
pub mod usage_report;
#[cfg(test)]
#[path = "usage_report/usage_report_tests.rs"]
mod usage_report_tests;

pub(crate) use xtask_app::{disposable_target, process_signals};
#[cfg(test)]
pub(crate) use xtask_checks::checks::cargo_citations;
pub(crate) use xtask_ci::ci;

#[cfg(test)]
pub(crate) use xtask_support::repository_root::resolve_repository_root as workspace_root_from_manifest_directory;

use xtask_support::cli::{CommandGroup, CommandSpec, HelpSection};

const BENCH_HELP_SECTIONS: &[HelpSection] = &[HelpSection {
    title: "Contracts, Speed Measurements & Analytics (xtask-bench)",
    entries: &[
        ("test-run", "Run a typed hardware or acceptance test target"),
        (
            "mlx-c-coverage-inventory",
            "Refresh MLX-C FFI coverage inventory",
        ),
        (
            "contract",
            "List or run hardware/model contracts (verification/contracts.yaml)",
        ),
        (
            "measure",
            "List or run standing measurements (verification/measurements.yaml)",
        ),
        (
            "measure-speed",
            "Measure reference-set throughput and compare ledgers",
        ),
        (
            "keep-model-cold",
            "Evict a model folder from macOS file cache",
        ),
        (
            "release-speed-table",
            "Render release speed comparison or reference set",
        ),
        (
            "small-mac-matrix",
            "Simulate smaller-Mac memory ceilings against local server",
        ),
        (
            "usage-report",
            "Report public GitHub & Hugging Face download metrics",
        ),
    ],
}];

const BENCH_COMMANDS: &[CommandSpec] = &[
    CommandSpec::rooted_exit("test-run", test_run::run),
    CommandSpec::rooted_exit(
        "mlx-c-coverage-inventory",
        test_run::refresh_coverage_inventory,
    ),
    CommandSpec::rooted_exit("contract", contract_catalog::run),
    CommandSpec::rooted_exit("measure", measure_catalog::run),
    CommandSpec::rooted("measure-speed", measure_speed::run),
    CommandSpec::standalone("keep-model-cold", measure_speed::keep_model_cold::run),
    CommandSpec::rooted("release-speed-table", release_speed::run),
    CommandSpec::rooted("small-mac-matrix", small_mac_matrix::run),
    CommandSpec::rooted("usage-report", usage_report::run),
];

pub const COMMAND_GROUP: CommandGroup = CommandGroup {
    binary_label: "xtask-bench",
    help_sections: BENCH_HELP_SECTIONS,
    commands: BENCH_COMMANDS,
};
