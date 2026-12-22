//! Shared Qwen 3.5 GPU model math, `Qwen3_5ModelBase`, draft-tree decode,
//! ANE MLP prefill, custom Metal kernel capability probes, and Qwen 3.5
//! Metal kernels (issue #3430).

pub use qwen_core::{
    ORNITH_1_0_35B_OPTIQ_4BIT_MODEL_ID, ORNITH_1_0_35B_OPTIQ_4BIT_REVISION, artifacts,
    configuration, decoder, quantizations, text, vision,
};
#[cfg(test)]
pub use qwen_core::{frozen_config_test_support, qwen4_exp_config_test_support};

pub mod dense;
#[cfg(feature = "direct-mlx")]
pub mod draft_tree_decode;
pub mod kernel_capability;
#[cfg(feature = "direct-mlx")]
pub(crate) mod metal_kernels;
pub mod model;
pub mod model_math;
#[cfg(feature = "direct-mlx")]
pub mod neural_engine;
#[cfg(feature = "direct-mlx")]
pub mod shared_execution;

#[cfg(feature = "direct-mlx")]
pub(crate) use ::artifact_validation;
pub use ::prism_hadamard as prism_hadamard_qwen35;
#[cfg(feature = "direct-mlx")]
use artifact_validation::*;
#[cfg(feature = "direct-mlx")]
use engine_core::*;
#[cfg(feature = "direct-mlx")]
#[doc(hidden)]
pub use engine_core::{
    AstroDecoderStateCacheLayout, InferenceEngineError, MlxInferenceExecution, inference_engine,
    memory,
};
#[cfg(feature = "direct-mlx")]
pub use model_math::gated_delta_sequence::{
    qwen3_5_gated_delta_kernel, qwen3_5_gated_delta_sequence,
};
#[cfg(feature = "direct-mlx")]
#[doc(hidden)]
pub use model_primitives::PerformanceAttribution;
pub use model_primitives::route_observation;
#[cfg(feature = "direct-mlx")]
use model_primitives::*;
#[cfg(feature = "direct-mlx")]
pub use text_generation::{RequestDecoderStateStack, TextInferenceRequest, TextSamplingStrategy};
#[cfg(feature = "direct-mlx")]
pub use vision::plan_qwen3_5_visual_astro_ssd_prompt_cache_block_inputs;
