//! Worker command arms: inbound `WorkerLoopCommand` dispatch, per-modality
//! request handlers, explicit model unload, and `astro_ssd_prompt_cache` clears.

pub(crate) mod astro_ssd_prompt_cache_clear;
pub(crate) mod command_arms;
pub(crate) mod decisions_request;
pub(crate) mod embeddings_request;
pub(crate) mod image_request;
pub(crate) mod model_unload_request;
pub(crate) mod ngram_database;
pub(super) mod request_kind_command_arms;
pub(crate) mod speech_request;
pub(crate) mod transcription_request;

#[cfg(test)]
mod command_arms_tests;
#[cfg(test)]
mod model_unload_request_tests;
