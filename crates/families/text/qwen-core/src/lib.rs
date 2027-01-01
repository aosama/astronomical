//! Shared Qwen 3.5 / Qwen 4 foundation (issue #3430): re-exports the
//! stateless `qwen-format` crate alongside artifact validation, Atlas pack
//! validation, memory-geometry calculations, and decoder state layouts.

pub use qwen_format::{
    ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID, ORNITH_1_0_35B_OPTIQ_4BIT_REVISION, configuration, decoder,
    quantizations, text, vision,
};
#[cfg(any(test, feature = "test-support"))]
pub use qwen_format::{frozen_config_test_support, qwen4_exp_config_test_support};

pub mod artifacts;

pub(crate) use ::artifact_validation;
use artifact_validation::*;
use engine_core::*;

pub use artifacts::Qwen3_5ArtifactValidationError;
pub use text::{Qwen3_5Tokenizer, Qwen3_5TokenizerError};
