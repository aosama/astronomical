//! How discovery recognizes the native 1-lane sparse MoE Qwen 3.5 chat family
//! (`qwen3_5_moe` and `qwen3_5_moe_vision`, including Expert Atlas bundles
//! whose `config.json` declares `model_type: "qwen3_5_moe"`).

mod family_description;

pub use family_description::{
    QWEN3_5_MOE_FAMILY_DESCRIPTION, QWEN3_5_MOE_MODEL_FAMILY, discover_qwen3_5_moe_model,
    recognizes_qwen3_5_moe_model_type,
};
