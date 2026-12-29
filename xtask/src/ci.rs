//! CI change classification, test-lane planning, cache maintenance, and verified-tree checks.

pub(crate) mod app_store_packaging_changed;
pub(crate) mod build_summary;
mod gh_cli;
pub(crate) mod github_actions_cache_prune;
pub(crate) mod model_loading_changed;
pub(crate) mod pre_push_plan;
pub(crate) mod sccache_save;
pub(crate) mod staged_package_scope;
pub(crate) mod test_lanes;
pub(crate) mod verified_tree;
pub(crate) mod verify_pushed;
pub(crate) mod version_only_bump;

#[cfg(test)]
mod app_store_packaging_changed_tests;
#[cfg(test)]
mod build_summary_tests;
#[cfg(test)]
mod github_actions_cache_prune_tests;
#[cfg(test)]
mod model_loading_changed_tests;
#[cfg(test)]
mod pre_push_plan_tests;
#[cfg(test)]
mod sccache_save_tests;
#[cfg(test)]
mod staged_package_scope_tests;
#[cfg(test)]
mod verify_pushed_tests;
#[cfg(test)]
mod version_only_bump_tests;
