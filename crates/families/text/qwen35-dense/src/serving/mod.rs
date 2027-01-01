//! Worker startup and owner-thread inference engine for `qwen35-dense`.

pub mod engine;
pub mod startup;

pub use engine::{Qwen35DenseInferenceExecution, Qwen35DenseTextEngine};
pub use startup::{
    Qwen35DenseChatStart, Qwen35DenseChatStartup, Qwen35DenseStartupError, start_qwen35_dense_chat,
};
