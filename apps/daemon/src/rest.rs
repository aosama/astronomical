//! The loopback REST surface: OpenAI-compatible endpoints, Anthropic Messages
//! endpoints, daemon configuration and operational control endpoints, and the
//! shared HTTP guards and translation utilities.
//!
//! `openai/` holds the OpenAI-compatible family and `anthropic/` the Anthropic
//! Messages family. `configuration/`, `control/`, and `shared/` group the
//! daemon configuration, operational control, and cross-family HTTP helpers,
//! re-exported here so existing `crate::rest::<module>` paths remain stable.

pub(crate) mod anthropic;
pub(crate) mod configuration;
pub(crate) mod control;
pub(crate) mod ngram;
pub(crate) mod openai;
pub(crate) mod shared;

pub(crate) use configuration::{
    config_document, config_reload, config_reveal, config_section_write, finder_reveal,
    maximum_mlx_memory, menu_bar_setting, neural_engine_prefill_setting,
};
pub(crate) use control::{
    astro_ssd_prompt_cache_clear, clients, experts, model_unload, problem_reports, skill_guide,
    status, system_one_endpoint, worker_replacement_wait,
};
pub(crate) use shared::{
    chat_diagnostics, chronological_instruction, loopback_browser_guard, reasoning_effort,
    request_body_budget, request_rejections, sse_keep_alive, tool_result_images,
};
