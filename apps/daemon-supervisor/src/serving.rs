//! Generation serving: request executors and their shared output contracts.

pub mod chat_generation_executor;
pub mod decisions_executor;
pub mod decisions_service;
pub mod embeddings_executor;
pub mod helper_model_resolution;
pub mod neural_engine_session_totals;
pub mod request_seed;
pub mod serving_session_snapshot;
pub mod skill_declaration;
pub mod speech_executor;
pub mod speech_service;
pub mod structured_output;
pub mod transcription_executor;
pub mod transcription_service;
pub mod worker_request_executor;

pub use chat_generation_executor::ChatGenerationStartFuture;
pub use worker_request_executor::GenerationOutcomeStartFuture;
