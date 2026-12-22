//! Repository tooling driven through `cargo xtask <command>`.
//!
//! Each subcommand is a typed port of the shell tool it replaces; the output
//! lines and exit codes are kept compatible so local habits, hooks, and CI
//! steps survive the move unchanged.

mod app_bundle;
mod bindgen_headers;
mod check_duplication;
#[cfg(test)]
#[path = "check_duplication/check_duplication_tests.rs"]
mod check_duplication_tests;
mod check_metal_kernels;
mod checks;
mod ci;
mod classify_scope;
#[cfg(test)]
#[path = "classify_scope/classify_scope_tests.rs"]
mod classify_scope_tests;
mod command_dispatch;
#[cfg(test)]
mod command_dispatch_tests;
mod convert_kev;
mod convert_laya;
mod crap_baseline;
#[cfg(test)]
#[path = "crap_baseline/crap_baseline_tests.rs"]
mod crap_baseline_tests;
mod disposable_target;
#[cfg(test)]
#[path = "disposable_target/disposable_target_tests.rs"]
mod disposable_target_tests;
mod docs_and_site;
mod fresh_mac;
mod function_length_exemptions;
#[cfg(test)]
#[path = "function_length_exemptions/function_length_exemptions_tests.rs"]
mod function_length_exemptions_tests;
mod measure_catalog;
mod measure_speed;
mod model_files;
mod native;
#[path = "disposable_target/signal_edge.rs"]
mod process_signals;
mod release;
mod release_speed;
mod rust_test_selection;
mod site_layout;
#[cfg(test)]
#[path = "site_layout/site_layout_tests.rs"]
mod site_layout_tests;
mod skill_site;
#[cfg(test)]
#[path = "skill_site/skill_site_tests.rs"]
mod skill_site_tests;
mod small_mac_matrix;
#[cfg(test)]
#[path = "small_mac_matrix/small_mac_matrix_tests.rs"]
mod small_mac_matrix_tests;
mod support;
mod test_run;
mod thin_talk_assets;
#[cfg(test)]
#[path = "thin_talk_assets/thin_talk_assets_tests.rs"]
mod thin_talk_assets_tests;
mod usage_report;
#[cfg(test)]
#[path = "usage_report/usage_report_tests.rs"]
mod usage_report_tests;

// Path-preserving re-exports for the grouped domain modules so internal
// `crate::<module>` references stay unchanged.
#[cfg(test)]
use checks::check_architecture_test_support;
use checks::{
    acceptance_feature_lint, audit_test_declarations, cargo_citations, check_architecture,
    check_architecture_discovery_crates, check_architecture_family_layer,
    check_architecture_layer_boundaries, check_architecture_test_lanes,
    check_architecture_xtask_layer, check_crates_alone, check_flag, check_mod_wiring,
    commit_identity, coverage_floor, function_length_budget, menu_contracts,
    model_serving_default_features, retired_native_scan, source_size, test_channel_isolation,
    tier_pyramid,
};
use ci::{
    app_store_packaging_changed, github_actions_cache_prune, model_loading_changed, pre_push_plan,
    sccache_save, staged_package_scope, test_lanes, verified_tree, version_only_bump,
};
use docs_and_site::{
    contract_catalog, notices, opencode_plugin_release, shared_palette, site_link_check, site_pages,
};
use native::{
    bootstrap_native_dependencies, host_platforms, install_verification_tools,
    native_dependency_manifest, native_fingerprint, native_store_paths, offline_model_tools,
    prewarm_native_build, tool_pins,
};
use support::{filesystem_helpers, step_log, workspace_source_walk};

#[cfg(test)]
pub(crate) use resolve_repository_root as workspace_root_from_manifest_directory;

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    command_dispatch::dispatch_xtask_command(arguments, resolve_repository_root)
}

fn resolve_repository_root() -> std::path::PathBuf {
    // cargo run sets CARGO_MANIFEST_DIR; a directly executed binary (the
    // contract tests invoke target/debug/xtask under a narrowed PATH) falls
    // back to walking up from the working directory to the workspace root.
    if let Ok(manifest_directory) = std::env::var("CARGO_MANIFEST_DIR") {
        return std::path::PathBuf::from(manifest_directory)
            .join("..")
            .canonicalize()
            .expect("the repository root should resolve above the xtask package");
    }
    let start_directory =
        std::env::current_dir().expect("the working directory should be readable");
    let mut candidate_directory: Option<std::path::PathBuf> = Some(start_directory);
    while let Some(candidate) = candidate_directory {
        let is_workspace_root = std::fs::read_to_string(candidate.join("Cargo.toml"))
            .map(|manifest_text| {
                manifest_text
                    .lines()
                    .any(|line| line.trim() == "[workspace]")
            })
            .unwrap_or(false);
        if is_workspace_root {
            return candidate;
        }
        candidate_directory = candidate.parent().map(Path::to_path_buf);
    }
    panic!("no workspace root found above the working directory");
}
