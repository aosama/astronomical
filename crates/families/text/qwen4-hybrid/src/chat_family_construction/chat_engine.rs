//! Re-exports the family-neutral boxed chat engine contract from
//! `text-generation` so internal `qwen35` modules keep their existing paths.

pub use text_generation::{ModelFamilyInferenceEngine, boxed_chat_engine};
