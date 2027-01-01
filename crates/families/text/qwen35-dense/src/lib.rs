//! Isolated native dense Qwen 3.5 model family (`qwen3_5`).
//!
//! Owns dense artifact validation (including optional `mtp/` dense MTP
//! sidecar), native 4,096-byte-aligned `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`
//! linear-attention fusion, native interleaved `[q_proj; k_proj; v_proj]`
//! full-attention fusion, dense `[gate_proj; up_proj]` MLP fusion, 1-lane
//! Gated DeltaNet / GQA forward passes, optional dense layer SSD streaming via
//! `engine_core::dense_streaming`, safetensors vision via `qwen-format`,
//! register-ordered DFlash2 speculative draft-tree verification, optional dense
//! MTP head execution, and chat worker startup.
//!
//! Zero dependency on `neural-engine`, `prism-hadamard`, `astro-expert-cache`,
//! `expert-atlas`, `qwen4-ngram-store`, `qwen-core`, `qwen-model-core`,
//! `qwen-backbone`, `qwen35`, `prism-ternary`, `config`, or `model-discovery`.

pub mod artifact;
#[cfg(feature = "direct-mlx")]
pub mod forward;
pub mod policy;
pub mod serving;
#[cfg(feature = "direct-mlx")]
pub mod speculative;
#[cfg(feature = "direct-mlx")]
pub mod weights;

pub use artifact::{
    Qwen35DenseArtifactValidationError, Qwen35DenseArtifactValidator, ValidatedQwen35DenseArtifact,
};
pub use qwen_format::text::Qwen3_5GenerationProcessor;
pub use serving::{
    Qwen35DenseChatStart, Qwen35DenseChatStartup, Qwen35DenseStartupError, start_qwen35_dense_chat,
};
