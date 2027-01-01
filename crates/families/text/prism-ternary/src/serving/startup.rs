//! Starting the isolated PrismML folded ternary chat family for the worker.

use qwen_format::text::{
    Qwen3_5GenerationProcessor, Qwen3_5TokenizerError, build_qwen_generation_processor,
};

use crate::artifact::{PrismTernaryArtifactValidationError, PrismTernaryArtifactValidator};
use crate::serving::engine::PrismTernaryTextEngine;

text_generation::define_chat_startup_shell!(
    PrismTernaryChatStart,
    PrismTernaryChatStartup,
    start_prism_ternary_chat,
    Qwen3_5GenerationProcessor,
    Qwen3_5TokenizerError,
    PrismTernaryTextEngine,
    PrismTernaryArtifactValidator,
    PrismTernaryArtifactValidationError,
    PrismTernaryStartupError,
    "prism-ternary",
    crate::serving::engine::PrismTernaryBackend,
    false,
    |artifact, chat_start| {
        if artifact.supports_image_input() {
            build_qwen_generation_processor(
                artifact.as_format_artifact(),
                chat_start.model_id.clone(),
                chat_start.maximum_context_tokens,
                chat_start.performance_attribution_enabled,
            )
        } else {
            let tokenizer_bytes = artifact
                .tokenizer_bytes()
                .ok_or(PrismTernaryStartupError::MissingTokenizer)?;
            Qwen3_5GenerationProcessor::from_folded_pack_text_dialect(
                tokenizer_bytes,
                &chat_start.model_id,
                artifact.config().vocabulary_size(),
                artifact.config().maximum_position_count(),
                chat_start.maximum_context_tokens,
                chat_start.maximum_output_tokens,
                true,
                chat_start.performance_attribution_enabled,
            )
        }
    }
);
