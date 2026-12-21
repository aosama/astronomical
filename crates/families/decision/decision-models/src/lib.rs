//! The decision shell of Astronomical (issues #2340, #2473, #3198): the decision
//! and embedding seams the worker drives, the engine shell every decision
//! family runs in, calibration and training, and the ModernBERT trunk Laya and
//! the ModernBERT embedding family share. The Qwen 3.5 backbone Kev and Clef
//! score on lives beside this crate in `qwen-decision-backbone`, keeping this
//! shell free of `qwen35`. Each family is a crate of its own beside this one:
//! `laya`, `kev`, `clef` and `modernbert`.
//!
//! It owns the optimizer and head-fitting integration with `decision-training`
//! (sibling decision crates depend on `decision-training` only for
//! `ParameterLayout`). The edge to the serving crate is one way, which
//! `cargo xtask check-architecture` enforces. The serving crate re-exports this
//! crate's root with a glob, so every name at this root stays unique across the
//! crates it re-exports.

pub mod decision_engine;

#[cfg(feature = "direct-mlx")]
pub mod decision_models;

pub mod embedding_engine;

#[cfg(feature = "direct-mlx")]
pub mod modernbert_trunk;

// The crates below these families, imported at the root so the families'
// `crate::...` paths into them read as they did inside the serving crate.
use engine_core::*;
// Only the direct-MLX families reach the model primitives through this.
#[cfg(feature = "direct-mlx")]
use model_primitives::*;

pub use decision_engine::{
    DecisionEngine, DecisionEngineLoadResult, DecisionEngineOutput, DecisionTrainingStep,
    DecisionUnavailableEngine,
};

#[cfg(feature = "direct-mlx")]
pub use decision_models::recorded_training::RecordedTrainingEngine;

pub use embedding_engine::{
    EmbeddingEngine, EmbeddingEngineLoadResult, EmbeddingEngineOutput, EmbeddingFamilyConstruction,
    EmbeddingUnavailableEngine,
};
