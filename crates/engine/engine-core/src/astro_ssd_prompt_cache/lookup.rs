//! Prefix lookup, partial-tail probing, and live-state restore helpers.

pub(in crate::astro_ssd_prompt_cache) mod partial_tail_probe;
pub mod prefix_lookup;
pub mod prefix_lookup_steps;
pub mod restore_support;
#[cfg(test)]
mod restore_support_tests;
#[cfg(test)]
pub(in crate::astro_ssd_prompt_cache) mod restore_support_tests_support;
