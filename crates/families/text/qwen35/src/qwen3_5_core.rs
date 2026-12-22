//! The shared Qwen3.5 family kernel (issue #1132, #3430).
//!
//! Configuration, artifact validation, quantization profiles, text, vision, and
//! decoder layouts live in `qwen-core`, and GPU model math, `Qwen3_5ModelBase`,
//! dense MLP weights, draft-tree decode, and ANE MLP prefill live in
//! `qwen-model-core`. Both are re-exported here so downstream callers keep a
//! single module path while Cargo enforces the one-way dependency DAG.

#[cfg(test)]
pub use qwen_core::{frozen_config_test_support, qwen4_exp_config_test_support};
pub use qwen_model_core::{
    ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID, ORNITH_1_0_35B_OPTIQ_4BIT_REVISION, artifacts,
    configuration, decoder, dense, model, model_math, quantizations, route_observation, text,
    vision,
};
#[cfg(feature = "direct-mlx")]
pub use qwen_model_core::{draft_tree_decode, neural_engine, shared_execution};
