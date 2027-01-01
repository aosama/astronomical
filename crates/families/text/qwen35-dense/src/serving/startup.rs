//! Starting the isolated native dense Qwen 3.5 chat family for the worker.

use qwen_format::text::{Qwen3_5GenerationProcessor, Qwen3_5TokenizerError};

use crate::artifact::{Qwen35DenseArtifactValidationError, Qwen35DenseArtifactValidator};
use crate::serving::engine::Qwen35DenseTextEngine;

text_generation::define_chat_startup_shell!(
    Qwen35DenseChatStart,
    Qwen35DenseChatStartup,
    start_qwen35_dense_chat,
    Qwen3_5GenerationProcessor,
    Qwen3_5TokenizerError,
    Qwen35DenseTextEngine,
    Qwen35DenseArtifactValidator,
    Qwen35DenseArtifactValidationError,
    Qwen35DenseStartupError,
    "qwen35-dense",
    crate::serving::engine::new_qwen35_dense_execution,
    |artifact, chat_start| {
        Qwen3_5GenerationProcessor::from_validated_artifact_with_effective_policy(
            artifact.as_format_artifact(),
            chat_start.model_id.clone(),
            chat_start.maximum_context_tokens,
            true,
            chat_start.performance_attribution_enabled,
        )
    }
);
