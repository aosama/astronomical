//! Starting the isolated native 1-lane sparse MoE Qwen 3.5 chat family.

use crate::artifact::{Qwen35MoeArtifactValidationError, Qwen35MoeArtifactValidator};
use crate::serving::engine::Qwen35MoeTextEngine;

qwen_format::define_qwen_chat_startup_shell!(
    types = (
        Qwen35MoeChatStart,
        Qwen35MoeChatStartup,
        start_qwen35_moe_chat,
        Qwen35MoeStartupError
    ),
    engine = (
        Qwen35MoeTextEngine,
        crate::serving::engine::Qwen35MoeBackend
    ),
    artifact = (Qwen35MoeArtifactValidator, Qwen35MoeArtifactValidationError),
    family = ("qwen35-moe", routed_experts = true)
);
