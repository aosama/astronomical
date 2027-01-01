//! Pure Apple Neural Engine chat family for pre-compiled Ternary-Bonsai-2-2B
//! bundles. Runs 100% on the Apple Neural Engine via Core ML multifunction
//! `MLState` programs with zero MLX or GPU memory usage.

mod aned_cache_budget;
mod bucket_preparation;
mod chat;
mod compiler_gate;
mod coreml_cache_hygiene;
mod dflash_chain_verification;
mod dflash_drafter_state;
mod dflash_payoff;
mod dflash_speculation;
mod dflash_tap_buffer;
mod engine;
mod loader;
pub mod policy;
mod prompt_cache_capture;
mod prompt_cache_layout;
mod prompt_cache_session;
mod sampling;
mod speculative_warmup;
mod startup;
pub mod vision;

pub use chat::{BonsaiAneChatError, BonsaiAneGenerationProcessor, BonsaiAneRequestLimits};
pub use chat_protocol::TagDelimitedReplyReader as BonsaiAneReplyReader;
pub use dflash_speculation::drafter_shape_from_manifest;
pub use engine::{BonsaiAneInferenceExecution, BonsaiAneTextEngine};
pub use loader::{
    BonsaiAneLoadError, BonsaiAneLoadOptions, LoadedBonsaiAneModel, load_bonsai_ane_bundle,
    load_bonsai_ane_bundle_with_options,
};
pub use prompt_cache_session::BonsaiAnePromptCacheConfig;
pub use startup::{
    BonsaiAneChatStart, BonsaiAneChatStartup, BonsaiAneStartupError, start_bonsai_ane_chat,
};
