//! Configuration inspection, editing, reload, and live memory-ceiling REST endpoints.

pub(crate) mod config_document;
pub(crate) mod config_reload;
pub(crate) mod config_reload_memory;
pub(crate) mod config_reveal;
pub(crate) mod config_section_write;
pub(crate) mod finder_reveal;
pub(crate) mod maximum_mlx_memory;
pub(crate) mod menu_bar_setting;
pub(crate) mod neural_engine_prefill_setting;

#[cfg(test)]
mod config_reload_tests;
#[cfg(test)]
mod menu_bar_setting_tests;
#[cfg(test)]
mod neural_engine_prefill_setting_tests;
