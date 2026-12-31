//! Shared Qwen 3.5 decision-backbone and layer-recomputation support for Kev
//! and Clef (issues #3198, #3727).
//!
//! Separated from `decision-models` and decoupled from `qwen-backbone` so both
//! ModernBERT families and chat families build independently.
#![cfg(feature = "direct-mlx")]

pub mod adapter_training;
pub mod dense_backbone;
pub mod qwen_backbone;
pub mod qwen_family_shell;
pub mod qwen_tokenizer;

pub use dense_backbone::DenseLayerAdditions as Qwen3_5LayerAdditions;
pub use model_primitives::gated_delta::differentiable_gated_delta::DifferentiableGatedDelta;
pub use text_generation::RequestDecoderStateStack;

use ::decision_models::*;
use ::model_primitives::*;
