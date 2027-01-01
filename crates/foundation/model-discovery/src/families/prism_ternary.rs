//! Shallow discovery for the isolated `prism-ternary` chat family
//! (`prism_hadamard_qwen35`).

mod family_description;
mod prism_hadamard_qwen35;

pub use family_description::{
    PRISM_HADAMARD_QWEN35_FAMILY_DESCRIPTION, discover_prism_hadamard_qwen35_model,
};
pub use prism_hadamard_qwen35::PRISM_HADAMARD_QWEN35_MODEL_FAMILY;
