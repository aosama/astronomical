//! Re-exports the family-neutral [`ChatFamilySettings`] from `text-generation`
//! beside the Qwen 3.5 startup bundle.

use crate::{EnginePlacement, Qwen3_5GenerationProcessor};

use super::ModelFamilyInferenceEngine;

pub use text_generation::ChatFamilySettings;

/// What Qwen 3.5 startup returns: the processor, the engine, and whether
/// the MLX memory limit holds the whole model. `model-serving` wraps the
/// processor; this crate does not name that wrapper.
pub struct Qwen3_5ChatStartup {
    pub generation_processor: Qwen3_5GenerationProcessor,
    pub inference_engine: ModelFamilyInferenceEngine,
    pub engine_placement: EnginePlacement,
}
