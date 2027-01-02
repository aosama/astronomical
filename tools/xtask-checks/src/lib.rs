//! Repository static checks, architecture and Metal kernel verification,
//! code-shape ratchets, and single-process parallel git-hook runners (`xtask-checks`).

pub mod check_duplication;
#[cfg(test)]
#[path = "check_duplication/check_duplication_tests.rs"]
mod check_duplication_tests;
pub mod check_metal_kernels;
pub mod checks;
pub mod crap_baseline;
#[cfg(test)]
#[path = "crap_baseline/crap_baseline_tests.rs"]
mod crap_baseline_tests;
pub mod function_length_exemptions;
#[cfg(test)]
#[path = "function_length_exemptions/function_length_exemptions_tests.rs"]
mod function_length_exemptions_tests;
pub mod hooks;

// Re-exports preserving concise internal module paths across checks.
#[cfg(test)]
pub(crate) use checks::check_architecture_test_support;
pub(crate) use checks::{
    check_architecture, check_architecture_family_layer, check_architecture_layer_boundaries,
    check_architecture_test_lanes, check_architecture_xtask_layer, commit_identity,
    function_length_budget, pre_push_plan, verify_pushed,
};
#[cfg(test)]
pub(crate) use checks::{
    check_crates_alone, check_mod_wiring, coverage_floor, model_serving_default_features,
};
pub(crate) use xtask_ci::ci::{staged_package_scope, test_lanes};
pub(crate) use xtask_ci::classify_scope;
pub(crate) use xtask_ci::native::host_platforms;
pub(crate) use xtask_ci::rust_test_selection;
pub(crate) use xtask_support::{step_log, workspace_source_walk};

#[cfg(test)]
pub(crate) use xtask_support::repository_root::resolve_repository_root as workspace_root_from_manifest_directory;

use std::path::Path;

use xtask_support::cli::{CommandGroup, CommandSpec, HelpSection};

const CHECKS_HELP_SECTIONS: &[HelpSection] = &[
    HelpSection {
        title: "Code-Shape & Static Checks (xtask-checks)",
        entries: &[
            (
                "check-architecture",
                "Verify Cargo crate-layering and test-lane rules",
            ),
            (
                "check-duplication",
                "Enforce repeated-block duplication ratchet",
            ),
            (
                "crap-baseline",
                "Enforce cargo-crap cyclomatic complexity ratchet",
            ),
            (
                "check-mod-wiring",
                "Verify every mod.rs holds wiring/re-exports only",
            ),
            (
                "check-metal-kernels",
                "Audit and offline-compile .metal kernels",
            ),
            (
                "source-size",
                "Verify authored source files stay within size limits",
            ),
            (
                "function-length-budget",
                "Enforce 80-line Clippy function budget",
            ),
            (
                "check-cargo-citations",
                "Verify Markdown cargo command citations",
            ),
            (
                "check-test-channel-isolation",
                "Verify tests never touch Stable channels",
            ),
            (
                "audit-test-declarations",
                "Detect orphaned files under tests/ trees",
            ),
            (
                "tier-pyramid",
                "Report unit/integration/e2e/acceptance distribution",
            ),
        ],
    },
    HelpSection {
        title: "Feature, Coverage & Git-Hook Runners (xtask-checks)",
        entries: &[
            ("commit-identity", "Verify commit author/committer identity"),
            (
                "pre-push-plan",
                "Decide which pre-push gates apply to pushed refs",
            ),
            (
                "verify-pushed",
                "Compile and lint pushed Rust package closure",
            ),
            (
                "model-serving-default-features",
                "Lint direct-mlx crates with default features",
            ),
            (
                "lint-acceptance-features",
                "Lint acceptance tests with all features",
            ),
            (
                "check-crates-alone",
                "Check each workspace crate on its own features",
            ),
            (
                "coverage-floor",
                "Enforce memory-policy line coverage floor",
            ),
            (
                "hook",
                "Run single-process parallel pre-commit or pre-push hooks",
            ),
        ],
    },
];

fn run_check_architecture(repository_root: &Path, _arguments: &[String]) -> Result<(), String> {
    checks::check_architecture::run(repository_root)
}

fn run_audit_test_declarations(
    repository_root: &Path,
    _arguments: &[String],
) -> Result<(), String> {
    checks::audit_test_declarations::run(repository_root)
}

fn run_tier_pyramid(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let should_update_baseline = arguments.iter().any(|arg| arg == "--update-baseline");
    checks::tier_pyramid::run(repository_root, should_update_baseline)
}

const CHECKS_COMMANDS: &[CommandSpec] = &[
    CommandSpec::rooted("check-architecture", run_check_architecture),
    CommandSpec::rooted("check-duplication", check_duplication::run),
    CommandSpec::rooted("check-mod-wiring", checks::check_mod_wiring::run),
    CommandSpec::rooted("check-metal-kernels", check_metal_kernels::run),
    CommandSpec::rooted("crap-baseline", crap_baseline::run),
    CommandSpec::rooted("source-size", checks::source_size::run),
    CommandSpec::rooted("coverage-floor", checks::coverage_floor::run),
    CommandSpec::standalone("commit-identity", checks::commit_identity::run),
    CommandSpec::rooted("pre-push-plan", checks::pre_push_plan::run),
    CommandSpec::rooted("verify-pushed", checks::verify_pushed::run),
    CommandSpec::rooted(
        "check-test-channel-isolation",
        checks::test_channel_isolation::run,
    ),
    CommandSpec::rooted(
        "lint-acceptance-features",
        checks::acceptance_feature_lint::run_where_buildable,
    ),
    CommandSpec::rooted(
        "function-length-budget",
        checks::function_length_budget::run,
    ),
    CommandSpec::rooted(
        "model-serving-default-features",
        checks::model_serving_default_features::run,
    ),
    CommandSpec::rooted("audit-test-declarations", run_audit_test_declarations),
    CommandSpec::rooted("check-cargo-citations", checks::cargo_citations::run),
    CommandSpec::rooted("check-crates-alone", checks::check_crates_alone::run),
    CommandSpec::rooted("tier-pyramid", run_tier_pyramid),
    CommandSpec::rooted("hook", hooks::run),
];

pub const COMMAND_GROUP: CommandGroup = CommandGroup {
    binary_label: "xtask-checks",
    help_sections: CHECKS_HELP_SECTIONS,
    commands: CHECKS_COMMANDS,
};
