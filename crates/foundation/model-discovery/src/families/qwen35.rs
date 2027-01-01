//! How discovery recognizes the Qwen 3.5 chat family (issue #2473, Step 5).
//! It lives in the family's own folder, beside the engine, and like discovery
//! it never links MLX, because the daemon recognizes folders through it.

mod family_description;
mod qwen3_5;

pub(crate) use family_description::discover_qwen3_5_family_model;
pub use family_description::{QWEN3_5_FAMILY_DESCRIPTION, discover_qwen3_5_model};
#[cfg(test)]
pub(crate) use qwen3_5::serves_vision;
pub use qwen3_5::{
    MINIMUM_SERVABLE_CONTEXT_WINDOW_TOKENS, QWEN3_5_MODEL_FAMILY, context_window_tokens,
    required_shard_file_names,
};
