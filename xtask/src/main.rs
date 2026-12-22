//! Repository tooling driven through `cargo xtask <command>`.
//!
//! Each subcommand is a typed port of the shell tool it replaces; the output
//! lines and exit codes are kept compatible so local habits, hooks, and CI
//! steps survive the move unchanged.

mod acceptance_feature_lint;
#[cfg(test)]
mod acceptance_feature_lint_tests;
mod app_bundle;
mod app_store_packaging_changed;
#[cfg(test)]
mod app_store_packaging_changed_tests;
mod audit_test_declarations;
#[cfg(test)]
mod audit_test_declarations_tests;
mod bindgen_headers;
mod bootstrap_native_dependencies;
#[cfg(test)]
mod bootstrap_native_dependencies_tests;
mod cargo_citations;
#[cfg(test)]
mod cargo_citations_tests;
mod check_architecture;
mod check_architecture_discovery_crates;
#[cfg(test)]
mod check_architecture_discovery_crates_tests;
mod check_architecture_family_layer;
#[cfg(test)]
mod check_architecture_family_layer_tests;
mod check_architecture_test_lanes;
#[cfg(test)]
mod check_architecture_test_lanes_tests;
#[cfg(test)]
mod check_architecture_test_support;
#[cfg(test)]
mod check_architecture_tests;
mod check_architecture_xtask_layer;
#[cfg(test)]
mod check_architecture_xtask_layer_tests;
mod check_crates_alone;
#[cfg(test)]
mod check_crates_alone_tests;
mod check_duplication;
#[cfg(test)]
mod check_duplication_tests;
mod check_flag;
#[cfg(test)]
mod check_flag_tests;
mod check_metal_kernels;
mod check_mod_wiring;
#[cfg(test)]
mod check_mod_wiring_tests;
mod classify_scope;
#[cfg(test)]
mod classify_scope_tests;
mod command_dispatch;
#[cfg(test)]
mod command_dispatch_tests;
mod commit_identity;
#[cfg(test)]
mod commit_identity_tests;
mod contract_catalog;
#[cfg(test)]
mod contract_catalog_tests;
mod convert_kev;
mod convert_laya;
mod coverage_floor;
#[cfg(test)]
mod coverage_floor_tests;
mod crap_baseline;
#[cfg(test)]
mod crap_baseline_tests;
mod disposable_target;
#[cfg(test)]
mod disposable_target_tests;
mod fresh_mac;
mod function_length_budget;
#[cfg(test)]
mod function_length_budget_tests;
mod function_length_exemptions;
#[cfg(test)]
mod function_length_exemptions_tests;
mod github_actions_cache_prune;
#[cfg(test)]
mod github_actions_cache_prune_tests;
mod host_platforms;
#[cfg(test)]
mod host_platforms_tests;
mod install_verification_tools;
#[cfg(test)]
mod install_verification_tools_tests;
mod measure_catalog;
mod measure_speed;
mod menu_contracts;
#[cfg(test)]
mod menu_contracts_tests;
mod model_files;
mod model_loading_changed;
#[cfg(test)]
mod model_loading_changed_tests;
mod model_serving_default_features;
#[cfg(test)]
mod model_serving_default_features_tests;
mod native_dependency_manifest;
#[cfg(test)]
mod native_dependency_manifest_tests;
mod native_fingerprint;
mod native_store_paths;
#[cfg(test)]
mod native_store_paths_tests;
mod notices;
#[cfg(test)]
mod notices_tests;
mod offline_model_tools;
#[cfg(test)]
mod offline_model_tools_tests;
mod opencode_plugin_release;
#[cfg(test)]
mod opencode_plugin_release_tests;
mod pre_push_plan;
#[cfg(test)]
mod pre_push_plan_tests;
mod prewarm_native_build;
#[cfg(test)]
mod prewarm_native_build_tests;
#[path = "disposable_target/signal_edge.rs"]
mod process_signals;
mod release;
mod release_speed;
mod retired_native_scan;
#[cfg(test)]
mod retired_native_scan_tests;
mod rust_test_selection;
#[cfg(test)]
mod sccache_save_tests;
mod shared_palette;
#[cfg(test)]
mod shared_palette_tests;
mod site_layout;
#[cfg(test)]
mod site_layout_tests;
mod site_link_check;
#[cfg(test)]
mod site_link_check_tests;
mod site_pages;
mod skill_site;
#[cfg(test)]
mod skill_site_tests;
mod small_mac_matrix;
#[cfg(test)]
mod small_mac_matrix_tests;
mod source_size;
#[cfg(test)]
mod source_size_tests;
mod staged_package_scope;
#[cfg(test)]
mod staged_package_scope_tests;
mod step_log;
mod test_channel_isolation;
#[cfg(test)]
mod test_channel_isolation_tests;
mod test_lanes;
mod test_run;
mod thin_talk_assets;
#[cfg(test)]
mod thin_talk_assets_tests;
mod tier_pyramid;
#[cfg(test)]
mod tier_pyramid_tests;
mod tool_pins;
#[cfg(test)]
mod tool_pins_tests;
mod usage_report;
#[cfg(test)]
mod usage_report_tests;
mod verified_tree;
mod version_only_bump;
#[cfg(test)]
mod version_only_bump_tests;

mod sccache_save;
mod workspace_source_walk;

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
