//! Self-contained dense Qwen3.5 backbone for the Kev and Clef decision
//! families, built directly over `qwen-format`, `model-primitives`,
//! `engine-core`, and `text-generation` with zero dependency on
//! `qwen-backbone` or `qwen-model-core`.

mod attention;
mod decoder_state_layout;
mod layer_additions;
mod linear_attention;
mod model;
mod weights;

pub use layer_additions::DenseLayerAdditions;
pub use model::{DecoderLayerRecomputation, DenseQwenModel};
