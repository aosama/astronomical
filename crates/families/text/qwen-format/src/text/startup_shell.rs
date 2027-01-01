//! Standard Qwen 3.5 text family chat startup shell helpers and macro.

use super::{Qwen3_5GenerationProcessor, Qwen3_5TokenizerError};
use crate::artifacts::ValidatedQwenArtifactCore;

/// Generates a standard Qwen 3.5 text family chat startup shell backed by
/// [`build_qwen_generation_processor`].
#[macro_export]
macro_rules! define_qwen_chat_startup_shell {
    (
        $start:ident,
        $startup:ident,
        $start_fn:ident,
        $engine:ty,
        $validator:ty,
        $validation_error:ty,
        $error:ident,
        $family_label:literal,
        $new_execution:path
    ) => {
        text_generation::define_chat_startup_shell!(
            $start,
            $startup,
            $start_fn,
            $crate::text::Qwen3_5GenerationProcessor,
            $crate::text::Qwen3_5TokenizerError,
            $engine,
            $validator,
            $validation_error,
            $error,
            $family_label,
            $new_execution,
            |artifact, chat_start| {
                $crate::text::build_qwen_generation_processor(
                    artifact.as_format_artifact(),
                    chat_start.model_id.clone(),
                    chat_start.maximum_context_tokens,
                    chat_start.performance_attribution_enabled,
                )
            }
        );
    };
}

/// Builds a [`Qwen3_5GenerationProcessor`] with the standard effective policy
/// used by isolated Qwen 3.5 text family startup shells.
pub fn build_qwen_generation_processor(
    artifact: &ValidatedQwenArtifactCore,
    model_id: String,
    maximum_context_tokens: u32,
    performance_attribution_enabled: bool,
) -> Result<Qwen3_5GenerationProcessor, Qwen3_5TokenizerError> {
    Qwen3_5GenerationProcessor::from_validated_artifact_with_effective_policy(
        artifact,
        model_id,
        maximum_context_tokens,
        true,
        performance_attribution_enabled,
    )
}
