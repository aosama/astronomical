//! Starting the isolated native 1-lane sparse MoE Qwen 3.5 chat family.

use crate::artifact::{Qwen35MoeArtifactValidationError, Qwen35MoeArtifactValidator};
use crate::serving::engine::Qwen35MoeTextEngine;

qwen_format::define_qwen_chat_startup_shell!(
    Qwen35MoeChatStart,
    Qwen35MoeChatStartup,
    start_qwen35_moe_chat,
    Qwen35MoeTextEngine,
    Qwen35MoeArtifactValidator,
    Qwen35MoeArtifactValidationError,
    Qwen35MoeStartupError,
    "qwen35-moe",
    crate::serving::engine::new_qwen35_moe_execution
);
