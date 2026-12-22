//! Per-modality worker command, capability, and validation contracts.

#[cfg(any(test, feature = "test-support"))]
pub mod chat_command_test_support;
pub(crate) mod chat_generation;
#[cfg(test)]
pub(crate) mod chat_generation_command_test_fixtures;
#[cfg(test)]
mod chat_generation_tests;
pub(crate) mod chat_generation_validation;
#[cfg(test)]
mod chat_generation_validation_limits_tests;
#[cfg(test)]
mod chat_generation_validation_tests;
pub(crate) mod decisions;
#[cfg(test)]
mod decisions_tests;
pub(crate) mod embeddings;
#[cfg(test)]
mod embeddings_tests;
pub(crate) mod image_generation;
#[cfg(test)]
mod image_generation_tests;
pub(crate) mod speech;
pub(crate) mod transcription;
