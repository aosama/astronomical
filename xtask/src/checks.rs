//! Repository architecture, code-shape, lint, isolation, and contract checks.

pub(crate) mod acceptance_feature_lint;
pub(crate) mod audit_test_declarations;
pub(crate) mod cargo_citations;
pub(crate) mod check_architecture;
pub(crate) mod check_architecture_discovery_crates;
pub(crate) mod check_architecture_family_layer;
pub(crate) mod check_architecture_layer_boundaries;
pub(crate) mod check_architecture_test_lanes;
#[cfg(test)]
pub(crate) mod check_architecture_test_support;
pub(crate) mod check_architecture_xtask_layer;
pub(crate) mod check_crates_alone;
pub(crate) mod check_flag;
pub(crate) mod check_mod_wiring;
pub(crate) mod commit_identity;
pub(crate) mod coverage_floor;
pub(crate) mod function_length_budget;
pub(crate) mod menu_contracts;
pub(crate) mod model_serving_default_features;
pub(crate) mod retired_native_scan;
pub(crate) mod source_size;
pub(crate) mod test_channel_isolation;
pub(crate) mod tier_pyramid;

#[cfg(test)]
mod acceptance_feature_lint_tests;
#[cfg(test)]
mod audit_test_declarations_tests;
#[cfg(test)]
mod cargo_citations_tests;
#[cfg(test)]
mod check_architecture_discovery_crates_tests;
#[cfg(test)]
mod check_architecture_family_layer_tests;
#[cfg(test)]
mod check_architecture_layer_boundaries_tests;
#[cfg(test)]
mod check_architecture_test_lanes_tests;
#[cfg(test)]
mod check_architecture_tests;
#[cfg(test)]
mod check_architecture_xtask_layer_tests;
#[cfg(test)]
mod check_crates_alone_tests;
#[cfg(test)]
mod check_flag_tests;
#[cfg(test)]
mod check_mod_wiring_tests;
#[cfg(test)]
mod commit_identity_tests;
#[cfg(test)]
mod coverage_floor_tests;
#[cfg(test)]
mod function_length_budget_tests;
#[cfg(test)]
mod menu_contracts_tests;
#[cfg(test)]
mod model_serving_default_features_tests;
#[cfg(test)]
mod retired_native_scan_tests;
#[cfg(test)]
mod source_size_tests;
#[cfg(test)]
mod test_channel_isolation_tests;
#[cfg(test)]
mod tier_pyramid_tests;
