//! Lean CI gatekeeper, change classifier, Rust test-impact selector, and
//! native-build/cache provisioning library (`xtask-ci`).

pub mod bindgen_headers;
pub mod ci;
pub mod classify_scope;
#[cfg(test)]
#[path = "classify_scope/classify_scope_tests.rs"]
mod classify_scope_tests;
pub mod native;
pub mod notices;
#[cfg(test)]
mod notices_tests;
pub mod rust_test_selection;

// Re-export support utilities and grouped submodules so moved code stays terse
// and readable while external crates import via clean domain modules.
#[cfg(test)]
pub(crate) use ci::{
    app_store_packaging_changed, github_actions_cache_prune, sccache_save, staged_package_scope,
};
pub(crate) use ci::{model_loading_changed, test_lanes, verified_tree, version_only_bump};
pub(crate) use native::{
    bootstrap_native_dependencies, native_dependency_manifest, native_store_paths, tool_pins,
};
#[cfg(test)]
pub(crate) use native::{host_platforms, install_verification_tools, offline_model_tools};
pub(crate) use xtask_support::{filesystem_helpers, step_log};

#[cfg(test)]
pub(crate) use xtask_support::repository_root::resolve_repository_root as workspace_root_from_manifest_directory;

use std::path::Path;

use xtask_support::cli::{CommandGroup, CommandSpec, HelpSection};

const CI_HELP_SECTIONS: &[HelpSection] = &[
    HelpSection {
        title: "CI Classification & Selection (xtask-ci)",
        entries: &[
            (
                "classify-scope",
                "Classify changed files and emit CI lane outputs",
            ),
            (
                "selected-cargo",
                "Run a Cargo alias narrowed to impacted packages",
            ),
            (
                "lane-cargo",
                "Expand a package-metadata test lane into a Cargo command",
            ),
            (
                "ci-build-summary",
                "Append Cargo timings and archive sizes to CI summary",
            ),
            (
                "model-loading-changed",
                "Check whether model-loading crates changed since a tag",
            ),
            (
                "app-store-packaging-changed",
                "Check whether App Store packaging inputs changed",
            ),
        ],
    },
    HelpSection {
        title: "Native Builds, Caches & Notices (xtask-ci)",
        entries: &[
            (
                "native-fingerprint",
                "Compute the content-addressed native build identity",
            ),
            (
                "bootstrap-native-dependencies",
                "Download and verify pinned native archives",
            ),
            (
                "prewarm-native-build",
                "Pre-build the native MLX store outside Cargo",
            ),
            (
                "provision-bindgen-headers",
                "Provision or verify patched MLX headers",
            ),
            (
                "install-verification-tools",
                "Install pinned sccache and cargo-about",
            ),
            (
                "save-sccache",
                "Enforce sccache size budget and decide whether to save",
            ),
            ("prune-caches", "Prune surplus GitHub Actions cache entries"),
            (
                "notices",
                "Regenerate or --check third-party Rust dependency notices",
            ),
        ],
    },
];

fn run_classify_scope(repository_root: &Path, _arguments: &[String]) -> Result<(), String> {
    classify_scope::run(repository_root)
}

fn run_prune_caches(arguments: &[String]) -> Result<(), String> {
    ci::github_actions_cache_prune::run(arguments.iter().cloned())
}

fn run_notices(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let is_check_only = arguments.iter().any(|argument| argument == "--check");
    notices::run(repository_root, is_check_only)
}

const CI_COMMANDS: &[CommandSpec] = &[
    CommandSpec::rooted("classify-scope", run_classify_scope),
    CommandSpec::rooted("selected-cargo", rust_test_selection::run_selected_cargo),
    CommandSpec::rooted("lane-cargo", ci::test_lanes::run),
    CommandSpec::rooted("ci-build-summary", ci::build_summary::run),
    CommandSpec::rooted("model-loading-changed", ci::model_loading_changed::run),
    CommandSpec::rooted(
        "app-store-packaging-changed",
        ci::app_store_packaging_changed::run,
    ),
    CommandSpec::rooted("native-fingerprint", native::native_fingerprint::run),
    CommandSpec::rooted(
        "bootstrap-native-dependencies",
        native::bootstrap_native_dependencies::run,
    ),
    CommandSpec::rooted("prewarm-native-build", native::prewarm_native_build::run),
    CommandSpec::rooted("provision-bindgen-headers", bindgen_headers::run),
    CommandSpec::rooted(
        "install-verification-tools",
        native::install_verification_tools::run,
    ),
    CommandSpec::standalone("save-sccache", ci::sccache_save::run),
    CommandSpec::standalone("prune-caches", run_prune_caches),
    CommandSpec::rooted("notices", run_notices),
];

pub const COMMAND_GROUP: CommandGroup = CommandGroup {
    binary_label: "xtask-ci",
    help_sections: CI_HELP_SECTIONS,
    commands: CI_COMMANDS,
};
