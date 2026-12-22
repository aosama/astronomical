//! Shared Qwen 3.5 decision-backbone and layer-recomputation support for Kev
//! and Clef (issue #3198).
//!
//! Separated from `decision-models` so ModernBERT families (`laya` and
//! `modernbert`) never compile `qwen35` or re-run in pull-request test
//! selection when Qwen chat families change.
#![cfg(feature = "direct-mlx")]

pub mod adapter_training;
pub mod qwen_backbone;
pub mod qwen_family_shell;
pub mod qwen_tokenizer;

pub use ::qwen_backbone::RequestDecoderStateStack;
pub use ::qwen_backbone::qwen3_5_core::model::layer_additions::Qwen3_5LayerAdditions;
pub use ::qwen_backbone::qwen3_5_core::model_math::differentiable_gated_delta::DifferentiableGatedDelta;

use ::decision_models::*;
use ::model_primitives::*;
use ::qwen_backbone::*;
