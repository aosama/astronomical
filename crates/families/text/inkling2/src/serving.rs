//! Serving Inkling 2 through the text shell's generation loop.
//!
//! The loop owns request checks, sampling, token emission, cancellation and
//! finalization. This module supplies what is this family's own: the
//! artifact it loads, the model the loop asks questions of, and the engine
//! state with the loop's hooks. The whole model is kept in memory; a limit
//! too small for that is refused at load until streaming lands (issue
//! #2772).

mod artifact;
mod engine_state;
mod loop_hooks;
mod model_loading;
mod prompt_reading;
mod reply_decoding;
mod serving_model;
mod start_generation;
mod startup;

pub use artifact::ValidatedInkling2Artifact;
pub use engine_state::{Inkling2InferenceExecution, Inkling2TextEngine};
pub use serving_model::Inkling2ServingModel;
pub use startup::{
    Inkling2ChatStart, Inkling2ChatStartup, Inkling2StartupError, start_inkling2_chat,
};
