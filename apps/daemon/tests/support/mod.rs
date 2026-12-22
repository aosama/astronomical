#![allow(dead_code)]

pub(crate) mod daemon;
pub(crate) mod daemon_ipc;
mod scripted_executor;

pub use scripted_executor::{
    MODEL_ID, ScriptedExecutor, default_chat_model_capabilities,
    worker_chunking_with_prompt_chunk_tokens,
};
