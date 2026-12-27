//! Non-chat and stepped helper request handlers: image generation, embeddings,
//! decisions, decision training, speech synthesis, and transcription.

pub(in crate::engine_backed_worker) mod decision_training;
pub(in crate::engine_backed_worker) mod decisions;
pub(in crate::engine_backed_worker) mod embeddings;
pub(in crate::engine_backed_worker) mod image_generation;
pub(in crate::engine_backed_worker) mod ngram_database;
pub(in crate::engine_backed_worker) mod single_shot_request;
pub(in crate::engine_backed_worker) mod speech;
pub(in crate::engine_backed_worker) mod stepped_request;
pub(in crate::engine_backed_worker) mod trained_tensors_handover_writing;
pub(in crate::engine_backed_worker) mod transcription;
