//! Native dependency bootstrap, fingerprinting, store paths, tool pins, and prewarm helpers.

pub(crate) mod bootstrap_native_dependencies;
pub(crate) mod host_platforms;
pub(crate) mod install_verification_tools;
pub(crate) mod model_sql;
pub(crate) mod native_dependency_manifest;
pub(crate) mod native_fingerprint;
pub(crate) mod native_store_paths;
pub(crate) mod offline_model_tools;
pub(crate) mod prewarm_native_build;
pub(crate) mod tool_pins;

#[cfg(test)]
mod bootstrap_native_dependencies_tests;
#[cfg(test)]
mod host_platforms_tests;
#[cfg(test)]
mod install_verification_tools_tests;
#[cfg(test)]
mod model_sql_tests;
#[cfg(test)]
mod native_dependency_manifest_tests;
#[cfg(test)]
mod native_store_paths_tests;
#[cfg(test)]
mod offline_model_tools_tests;
#[cfg(test)]
mod prewarm_native_build_tests;
#[cfg(test)]
mod tool_pins_tests;
