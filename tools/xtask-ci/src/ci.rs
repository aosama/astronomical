//! CI build orchestration, cache lifecycle, test-lane assembly, and release-diff
//! helpers used by GitHub Actions workflows and downstream tooling crates.

pub mod app_store_packaging_changed;
#[cfg(test)]
mod app_store_packaging_changed_tests;
pub mod build_summary;
#[cfg(test)]
mod build_summary_tests;
pub mod gh_cli;
pub mod github_actions_cache_prune;
#[cfg(test)]
mod github_actions_cache_prune_tests;
pub mod model_loading_changed;
#[cfg(test)]
mod model_loading_changed_tests;
pub mod sccache_save;
#[cfg(test)]
mod sccache_save_tests;
pub mod staged_package_scope;
#[cfg(test)]
mod staged_package_scope_tests;
pub mod test_lanes;
pub mod verified_tree;
pub mod version_only_bump;
#[cfg(test)]
mod version_only_bump_tests;
