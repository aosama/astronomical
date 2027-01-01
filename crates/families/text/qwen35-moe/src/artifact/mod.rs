//! Artifact validation and expert layer planning for native 1-lane sparse
//! MoE Qwen 3.5 checkpoints (`qwen3_5_moe`, `qwen3_5_moe_vision`, and Expert
//! Atlas bundles declaring `model_type: "qwen3_5_moe"`).

mod atlas_artifact;
mod moe_artifact;
pub mod moe_layer_plan;

pub use moe_artifact::{
    Qwen35MoeArtifactValidationError, Qwen35MoeArtifactValidator, ValidatedQwen35MoeArtifact,
    declares_qwen35_moe,
};
pub use moe_layer_plan::{build_moe_expert_layer_plans, expert_layer_plans_for_artifact};
