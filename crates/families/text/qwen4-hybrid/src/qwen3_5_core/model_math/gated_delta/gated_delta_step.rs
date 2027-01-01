//! Thin Qwen 3.5 wrapper around `text_generation::layers::gated_delta_layer`
//! and `model_primitives::gated_delta::gated_delta_step`.

pub use model_primitives::gated_delta::gated_delta_step::{
    evaluate_linear_attention_section, gated_delta_error, qwen3_5_gated_delta_step,
};
pub use text_generation::layers::gated_delta_layer::normalize_gdn_convolution_weight as normalize_linear_attention_convolution_weight;
