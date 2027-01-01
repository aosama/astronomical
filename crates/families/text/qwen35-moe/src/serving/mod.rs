//! Owner-thread engine and worker startup shell for `qwen35-moe`.

pub mod engine;
pub mod startup;

pub use engine::Qwen35MoeTextEngine;
pub use startup::{
    Qwen35MoeChatStart, Qwen35MoeChatStartup, Qwen35MoeStartupError, start_qwen35_moe_chat,
};
