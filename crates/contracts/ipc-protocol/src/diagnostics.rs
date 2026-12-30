//! Worker telemetry, prompt-cache diagnostics, and execution reports.

pub(crate) mod astro_ssd_prompt_cache_diagnostics;
#[cfg(test)]
mod astro_ssd_prompt_cache_diagnostics_tests;
pub(crate) mod custom_metal_kernel_report;
pub(crate) mod draft_model_status;
pub(crate) mod expert_layer_seating;
pub(crate) mod neural_engine_chunk_report;
pub(crate) mod neural_engine_prefill_status;
pub(crate) mod neural_engine_vision_status;
pub(crate) mod parallel_slots_status;
pub(crate) mod prompt_processing_chunk_report;
#[cfg(test)]
mod prompt_processing_progress_protocol_tests;
pub(crate) mod reply_memory_record;
pub(crate) mod request_drafting_statistics;
pub(crate) mod worker_event_diagnostics;
pub(crate) mod worker_memory_ledger_snapshot;
