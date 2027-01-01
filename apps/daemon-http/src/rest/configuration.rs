//! Configuration inspection, editing, reload, and live memory-ceiling REST endpoints.

pub mod config_document;
pub mod config_reload;
pub mod config_reload_memory;
pub mod config_reveal;
pub mod config_section_write;
pub mod finder_reveal;
pub mod maximum_mlx_memory;
pub mod menu_bar_setting;
pub mod neural_engine_prefill_setting;

#[cfg(test)]
mod config_reload_tests;
#[cfg(test)]
mod neural_engine_prefill_setting_tests;
