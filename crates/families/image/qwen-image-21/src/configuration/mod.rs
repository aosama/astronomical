//! Typed configuration profiles for the reviewed Qwen-Image-2.1 MLX artifact.
//!
//! Each component config is parsed strictly (`deny_unknown_fields`) and pinned to the reviewed
//! geometry so an engine only ever runs against the package shape the committed oracles were
//! generated from.

mod pipeline;
mod scheduler;
mod shared_validation;
pub mod text_encoder;
pub mod transformer;
pub mod vae;

pub use pipeline::QwenImage21PipelineConfig;
pub use scheduler::QwenImage21SchedulerConfig;
pub use shared_validation::{QwenImage21ConfigError, quantized_group_count, quantized_row_count};
pub use text_encoder::QwenImage21TextEncoderConfig;
pub use transformer::QwenImage21TransformerConfig;
pub use vae::QwenImage21VaeConfig;

use shared_validation::{QuantizationDocument, parse_document, require, reviewed_quantization};
