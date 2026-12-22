//! Shared Qwen 3.5 / Qwen 4 foundation (issue #3430): configuration,
//! artifact validation and shard plumbing, OptiQ quantization profiles,
//! decoder state layouts, the text stack (tokenizer, prompt, output parser,
//! sampler), and the vision processor/encoder.
//!
//! This crate sits below the Qwen GPU math, Flash-Next extensions, streaming
//! backbone, and chat serving crates so artifact validation, tokenization,
//! and configuration compile and test independently without Metal kernels.

/// The frozen Ornith 1.0 sparse-artifact model identity, shared by every
/// Qwen3.5 engine and the beside-source test fixtures.
pub const ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID: &str = "Ornith-1.0-35B-OptiQ-4bit";
pub const ORNITH_1_0_35B_OPTIQ_4BIT_REVISION: &str = "ce62c23d34b91d84f838e0b292d517dbe4b9b60f";

pub mod artifacts;
pub mod configuration;
pub mod decoder;
#[cfg(any(test, feature = "test-support"))]
pub mod frozen_config_test_support;
pub mod quantizations;
#[cfg(any(test, feature = "test-support"))]
pub mod qwen4_exp_config_test_support;
pub mod text;
pub mod vision;

pub(crate) use ::artifact_validation;
pub use ::prism_hadamard as prism_hadamard_qwen35;
use artifact_validation::*;
use engine_core::*;
use model_primitives::*;
use text_generation::TextInferenceRequest;

pub use artifacts::Qwen3_5ArtifactValidationError;
pub use text::{Qwen3_5Tokenizer, Qwen3_5TokenizerError};
