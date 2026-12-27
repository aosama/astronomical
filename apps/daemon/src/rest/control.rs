//! Daemon operational control, status, diagnostics, and System One REST endpoints.

pub(crate) mod astro_ssd_prompt_cache_clear;
pub(crate) mod clients;
pub(crate) mod expert_placement;
pub(crate) mod experts;
pub(crate) mod model_unload;
pub(crate) mod problem_reports;
pub(crate) mod skill_guide;
pub(crate) mod status;
pub(crate) mod system_one_endpoint;
pub(crate) mod worker_replacement_wait;

#[cfg(test)]
mod expert_placement_tests;
#[cfg(test)]
mod experts_tests;
