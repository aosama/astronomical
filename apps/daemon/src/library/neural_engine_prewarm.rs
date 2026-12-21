//! Automatic background Apple Neural Engine pre-specialization for installed
//! pure-ANE (`bonsai_ane`) models after download publication, folder discovery,
//! and macOS OS updates.

mod coordinator;
mod os_build;
mod stamp_store;
mod worker_signing_identity;

pub use coordinator::{NeuralEnginePrewarmTarget, keep_neural_engine_models_prewarmed};
