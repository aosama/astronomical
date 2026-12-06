//! Pure Apple Neural Engine chat family for pre-compiled Ternary-Bonsai-2-2B
//! bundles. Runs 100% on the Apple Neural Engine via Core ML multifunction
//! `MLState` programs with zero MLX or GPU memory usage.

mod chat;
mod engine;
mod loader;
mod startup;
mod tool_calls;

pub use chat::{
    BonsaiAneChatError, BonsaiAneGenerationProcessor, BonsaiAneReplyReader, BonsaiAneRequestLimits,
};
pub use engine::{BonsaiAneInferenceExecution, BonsaiAneTextEngine};
pub use loader::{BonsaiAneLoadError, LoadedBonsaiAneModel, load_bonsai_ane_bundle};
pub use startup::{
    BonsaiAneChatStart, BonsaiAneChatStartup, BonsaiAneStartupError, start_bonsai_ane_chat,
};
