//! Isolated PrismML Hadamard-rotated 2-bit group-128 folded ternary model
//! family (`prism_hadamard_qwen35`).
//!
//! Owns folded ternary pack validation, signed block Hadamard rotation
//! kernels and probes, 2-bit register-ordered weights and sibling fusion,
//! 1-lane Gated DeltaNet / GQA forward passes, optional dense layer streaming
//! via `engine_core::dense_streaming`, safetensors vision via `qwen-format`,
//! DFlash2 speculative draft-tree verification, and chat worker startup.
//! Zero dependency on `qwen-core`, `qwen-model-core`, `qwen-backbone`,
//! `qwen35`, `neural-engine`, `astro-expert-cache`, `expert-atlas`, or
//! `qwen4-ngram-store`.

pub mod artifact;
#[cfg(feature = "direct-mlx")]
pub mod forward;
#[cfg(feature = "direct-mlx")]
pub(crate) mod metal_kernels {
    include!(concat!(env!("OUT_DIR"), "/metal_kernels.rs"));
}
pub mod policy;
pub mod rotation;
pub mod serving;
#[cfg(feature = "direct-mlx")]
pub mod speculative;
#[cfg(feature = "direct-mlx")]
pub mod weights;

pub use artifact::{
    PrismTernaryArtifactValidationError, PrismTernaryArtifactValidator,
    ValidatedPrismTernaryArtifact,
};
pub use qwen_format::text::Qwen3_5GenerationProcessor;
#[cfg(feature = "direct-mlx")]
pub use rotation::prism_hadamard_probes::PRISM_HADAMARD_SIGNED_ROTATION;
pub use serving::{
    PrismTernaryChatStart, PrismTernaryChatStartup, PrismTernaryStartupError,
    start_prism_ternary_chat,
};
