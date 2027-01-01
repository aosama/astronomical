//! Worker IPC event handling: readiness handshakes, unsolicited health
//! publications, per-modality completion and progress dispatch, and failure
//! reactions.

pub(super) mod chat_event_handler;
pub mod decisions_event;
pub mod embeddings_event;
pub mod event_handler;
pub mod event_reaction;
pub mod image_event;
pub mod readiness_event;
pub(super) mod request_event_dispatch;
pub(super) mod single_shot_event;
pub mod speech_event;
pub mod transcription_event;
pub(super) mod undelivered_training_result;

#[cfg(test)]
mod event_handler_tests;
#[cfg(test)]
mod event_reaction_tests;
