//! Starting the isolated native dense Qwen 3.5 chat family for the worker.

use crate::artifact::{Qwen35DenseArtifactValidationError, Qwen35DenseArtifactValidator};
use crate::serving::engine::Qwen35DenseTextEngine;

qwen_format::define_qwen_chat_startup_shell!(
    Qwen35DenseChatStart,
    Qwen35DenseChatStartup,
    start_qwen35_dense_chat,
    Qwen35DenseTextEngine,
    Qwen35DenseArtifactValidator,
    Qwen35DenseArtifactValidationError,
    Qwen35DenseStartupError,
    "qwen35-dense",
    crate::serving::engine::new_qwen35_dense_execution
);
