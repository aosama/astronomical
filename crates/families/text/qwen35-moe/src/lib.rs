//! Isolated native 1-lane sparse MoE Qwen 3.5 model family (`qwen3_5_moe`).
//!
//! Owns sharded safetensors and Expert Atlas artifact validation (including
//! optional in-checkpoint `language_model.mtp.*` MoE MTP head metadata),
//! native `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]` linear-attention
//! fusion, native interleaved `[q_proj; k_proj; v_proj]` full-attention fusion
//! (standard, `linear`, and `YaRN` RoPE scaling), sparse MoE execution and
//! `astro_expert_cache` paging, safetensors vision via `qwen-format`,
//! DFlash2 speculative draft-tree verification, 1-lane MoE MTP head drafting,
//! and chat worker startup.
//!
//! Zero dependency on `neural-engine`, `prism-hadamard`, `qwen4-ngram-store`,
//! `qwen4-flash-next`, `qwen-core`, `qwen-model-core`, `qwen-backbone`,
//! `qwen35`, `prism-ternary`, `qwen35-dense`, `config`, or `model-discovery`.

pub mod artifact;
#[cfg(feature = "direct-mlx")]
pub mod forward;
pub mod memory_budget;
#[cfg(feature = "direct-mlx")]
pub mod paging;
pub mod policy;
pub mod serving;
#[cfg(feature = "direct-mlx")]
pub mod speculative;
#[cfg(feature = "direct-mlx")]
pub mod weights;

pub use artifact::{
    Qwen35MoeArtifactValidationError, Qwen35MoeArtifactValidator, ValidatedQwen35MoeArtifact,
    declares_qwen35_moe,
};
pub use qwen_format::text::Qwen3_5GenerationProcessor;
pub use serving::{
    Qwen35MoeChatStart, Qwen35MoeChatStartup, Qwen35MoeStartupError, start_qwen35_moe_chat,
};
