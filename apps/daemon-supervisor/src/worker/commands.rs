//! Worker command arms: inbound `WorkerLoopCommand` dispatch, per-modality
//! request handlers, explicit model unload, and `astro_ssd_prompt_cache` clears.

pub mod astro_ssd_prompt_cache_clear;
pub mod command_arms;
pub mod decisions_request;
pub mod embeddings_request;
pub mod image_request;
pub mod model_unload_request;
pub mod ngram_database;
pub(super) mod request_kind_command_arms;
pub mod speech_request;
pub mod transcription_request;

#[cfg(test)]
mod command_arms_tests;
