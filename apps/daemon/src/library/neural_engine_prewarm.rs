//! Automatic background Apple Neural Engine pre-specialization for installed
//! pure-ANE (`bonsai_ane`) models after download publication, folder discovery,
//! and macOS OS updates.

mod coordinator;

pub use coordinator::{NeuralEnginePrewarmTarget, keep_neural_engine_models_prewarmed};
pub(crate) use model_library::neural_engine_prewarm::{
    os_build, stamp_store, worker_signing_identity,
};
