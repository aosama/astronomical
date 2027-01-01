//! Stateless Qwen 3.5 / Qwen 4 wire and checkpoint format crate:
//! configuration parsing, safetensors shard indexing, `OptiQ`/`oQ`
//! quantization provenance, tokenizer / prompt renderer / output parser, and
//! the standard safetensors vision encoder.
//!
//! Governed by `support-crate-dependency-ceiling`: this crate never depends on
//! `astro-expert-cache`, `expert-atlas`, `neural-engine`, `prism-hadamard`,
//! `qwen4-ngram-store`, `config`, or `model-discovery`.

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
use artifact_validation::{TensorDtype, TensorProfile};
#[cfg(feature = "direct-mlx")]
pub use artifacts::QwenVisionSidecarArtifact;
pub use artifacts::{QwenFormatArtifact, qwen3_5_language_tensor_profiles};
#[cfg(feature = "direct-mlx")]
use engine_core::{InferenceEngineError, PersistentVisualEmbeddingKey};
use engine_core::{model_generation_processor, structured_generation};
#[cfg(feature = "direct-mlx")]
use model_primitives::gpu_token_sampling;
use model_primitives::{PerformanceAttribution, PerformanceOperation, sampling_seed};
pub use text::{Qwen3_5Tokenizer, Qwen3_5TokenizerError};
use text_generation::TextInferenceRequest;
