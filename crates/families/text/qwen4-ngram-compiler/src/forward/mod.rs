//! Module declarations and re-exports for Qwen4's stateful and differentiable MLX forward passes.

pub mod full_attention;
pub(crate) mod gated_delta_chunkwise;
pub mod linear_attention;
pub mod model_pass;
pub mod moe_layer;
pub mod norms_and_lanes;
pub mod ple_ngram;

pub use model_pass::{
    CheckpointedPostPleStack, DifferentiableForwardOutput, DifferentiableNgramOverride,
    Qwen4SessionState, forward_supervised_window_stateful, forward_tokens_stateful,
    forward_until_ple_layer_input,
};
pub use ple_ngram::PleForwardDiagnostics;
