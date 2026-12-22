//! The shared Qwen3.5 family kernel (issue #1132).
//!
//! Configuration, artifact validation and shard plumbing, OptiQ quantization
//! profiles, the text stack (tokenizer, prompt, output parser, sampler), the
//! vision stack, and decoder layouts live in `qwen-core` and are re-exported
//! here; GPU model math, `Qwen3_5ModelBase`, dense MLP weights, draft-tree
//! decode, and ANE MLP prefill live below. The one text model,
//! `Qwen3_5TextModel` in `qwen3_5_text`, is built on it.
//!
//! Dependency direction: `qwen3_5_text` may import from here. This module
//! never imports from the model modules.

pub use qwen_core::{
    ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID, ORNITH_1_0_35B_OPTIQ_4BIT_REVISION, artifacts,
    configuration, decoder, quantizations, text, vision,
};
#[cfg(test)]
pub use qwen_core::{frozen_config_test_support, qwen4_exp_config_test_support};

pub mod dense;
#[cfg(feature = "direct-mlx")]
pub mod draft_tree_decode;
pub mod model;
pub mod model_math;
#[cfg(feature = "direct-mlx")]
pub mod neural_engine;
#[cfg(feature = "direct-mlx")]
pub mod shared_execution;
pub use model_primitives::route_observation;
