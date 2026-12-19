//! Generation serving: request executors and their shared output contracts.

pub(crate) mod chat_generation_executor;
pub(crate) mod decisions_executor;
pub(crate) mod decisions_service;
pub(crate) mod embeddings_executor;
pub(crate) mod helper_model_resolution;
pub(crate) mod neural_engine_session_totals;
pub(crate) mod request_seed;
pub(crate) mod serving_session_snapshot;
pub(crate) mod skill_declaration;
pub(crate) mod speech_executor;
pub(crate) mod speech_service;
pub(crate) mod structured_output;
pub(crate) mod transcription_executor;
pub(crate) mod transcription_service;
pub(crate) mod worker_request_executor;

pub(crate) use chat_generation_executor::ChatGenerationStartFuture;
pub(crate) use worker_request_executor::GenerationOutcomeStartFuture;
