//! Exact expected tensor profiles (name, dtype, shape) for the reviewed Qwen-Image-2.1 MLX
//! weight components.

#[cfg(test)]
mod profile_test_support;
mod profile_types;
mod text_encoder;
mod transformer;
mod vae;

pub use profile_types::QwenImage21TensorProfile;
pub use text_encoder::text_encoder_tensor_profiles;
pub use transformer::transformer_tensor_profiles;
pub use vae::vae_tensor_profiles;

use profile_types::quantized_linear;
