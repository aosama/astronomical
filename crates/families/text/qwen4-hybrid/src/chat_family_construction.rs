//! How Qwen 3.5 starts a chat model (issue #2473). Engine selection, dense
//! placement and startup failures live here with the family. The worker's
//! construction trait lives in `model-serving` and calls
//! [`initialize_qwen3_5_model`]; this crate does not depend on that one.

mod chat_engine;
#[cfg(feature = "direct-mlx")]
mod qwen3_5_engine_selection;
#[cfg(feature = "direct-mlx")]
mod qwen3_5_model_startup;
#[cfg(feature = "direct-mlx")]
mod qwen3_5_model_startup_error;
#[cfg(all(test, feature = "direct-mlx"))]
mod qwen3_5_model_startup_error_tests;
#[cfg(feature = "direct-mlx")]
mod qwen3_5_prompt_chunk_settlement;
#[cfg(feature = "direct-mlx")]
mod qwen3_5_startup_storage;

pub use chat_engine::{ModelFamilyInferenceEngine, boxed_chat_engine};
#[cfg(feature = "direct-mlx")]
pub(crate) use qwen3_5_engine_selection::{ModelChunkArchitecture, engine_start_choice};
#[cfg(feature = "direct-mlx")]
pub use qwen3_5_model_startup::{
    Qwen4HybridHostServices, initialize_qwen3_5_model,
    initialize_qwen4_hybrid_model_with_host_services,
};
#[cfg(feature = "direct-mlx")]
pub use qwen3_5_model_startup_error::Qwen3_5ModelStartupError;
#[cfg(feature = "direct-mlx")]
pub(crate) use qwen3_5_prompt_chunk_settlement::{
    SettledPromptChunk, settle_prompt_chunk, this_macs_prompt_chunk_gpu,
};
#[cfg(feature = "direct-mlx")]
pub use qwen3_5_startup_storage::ProgramCacheDirectoryResolver;

#[cfg(feature = "direct-mlx")]
mod family_types;

#[cfg(feature = "direct-mlx")]
pub use family_types::*;
