//! Startup constructors and declarative macros wiring isolated 1-lane hybrid
//! text families (`qwen35-dense`, `prism-ternary`, and `qwen35-moe`) onto
//! [`HybridTextInferenceExecution`].

#[cfg(feature = "direct-mlx")]
use engine_core::inference_engine::InferenceEngineError;
#[cfg(feature = "direct-mlx")]
use memory_policy::placement::EnginePlacement;
#[cfg(feature = "direct-mlx")]
use model_primitives::{PerformanceAttribution, PerformanceAttributionLog};

#[cfg(feature = "direct-mlx")]
use super::backend::{HybridEngineSettings, HybridServingBackend};
#[cfg(feature = "direct-mlx")]
use super::engine::HybridTextInferenceExecution;
#[cfg(feature = "direct-mlx")]
use crate::TextChatStartCommon;
#[cfg(feature = "direct-mlx")]
use crate::engine_errors::fatal_engine_error;
#[cfg(feature = "direct-mlx")]
use crate::family_execution_policy::{detect_prompt_chunk_gpu, settle_policy_prompt_chunk};
#[cfg(feature = "direct-mlx")]
use crate::generation_loop::engine_construction::TextMlxEngineConstructors;
#[cfg(feature = "direct-mlx")]
use crate::generation_loop::execution_core::TextExecutionCoreSettings;
#[cfg(feature = "direct-mlx")]
use crate::generation_loop::prompt_processing_chunk_sizer::PromptProcessingChunkSizer;

/// Resolves startup [`EnginePlacement`], policy-driven prompt chunk sizing, and
/// constructs the owner-thread [`engine_core::MlxInferenceEngine`].
#[cfg(feature = "direct-mlx")]
pub fn start_hybrid_serving_engine<B: HybridServingBackend>(
    validated_artifact: B::Artifact,
    chat_start: TextChatStartCommon,
    think_end_token_id: u32,
    has_routed_experts: bool,
) -> Result<
    (
        engine_core::mlx_inference_engine::MlxInferenceEngine<HybridTextInferenceExecution<B>>,
        EnginePlacement,
    ),
    InferenceEngineError,
> {
    let policy = B::execution_policy(&validated_artifact);
    let startup_placement = B::startup_engine_placement(
        &validated_artifact,
        &chat_start.model_directory,
        chat_start.active_memory_limit_bytes,
        policy,
    )?;
    let settled_chunk = settle_policy_prompt_chunk(
        chat_start.chunking.prompt_processing_chunk_size_tokens,
        policy,
        startup_placement.holds_whole_model(),
        has_routed_experts,
        detect_prompt_chunk_gpu(),
    );
    let prompt_processing_chunk_sizer =
        PromptProcessingChunkSizer::for_chunk_size_tokens(settled_chunk.chunk_tokens)
            .map_err(|sizer_error| fatal_engine_error(sizer_error.to_string()))?;
    let mut settled_chunking = chat_start.chunking;
    settled_chunking.prompt_processing_chunk_size_tokens = Some(settled_chunk.chunk_tokens);
    let loading_attribution = if chat_start.performance_attribution_enabled {
        PerformanceAttribution::enabled()
    } else {
        PerformanceAttribution::disabled()
    };
    let engine =
        engine_core::mlx_inference_engine::MlxInferenceEngine::new_with_execution_core_settings(
            TextExecutionCoreSettings {
                validated_artifact,
                active_memory_limit_bytes: chat_start.active_memory_limit_bytes,
                mlx_buffer_cache_limit_bytes: chat_start.mlx_buffer_cache_limit_bytes,
                astro_ssd_prompt_cache_disk_store_config: chat_start.astro_ssd_prompt_cache,
                prompt_processing_chunk_sizer,
                think_end_token_id,
                model_directory: chat_start.model_directory,
                maximum_context_tokens: chat_start.maximum_context_tokens,
                chunking: settled_chunking,
                model_loading_performance_attribution: loading_attribution,
                performance_attribution_log: PerformanceAttributionLog::disabled(),
            },
            HybridEngineSettings {
                backend: B::default(),
                prompt_chunk_report: Some(settled_chunk.report),
            },
        )?;
    Ok((engine, startup_placement))
}

/// Defines a family's `*ChatStart` alias, `*ChatStartup` struct (including
/// `engine_placement`), `*StartupError` enum, and `start_*_chat` entry point.
#[macro_export]
macro_rules! define_chat_startup_shell {
    (
        $chat_start:ident, $startup:ident, $start_fn:ident,
        $processor:ty, $tok_err:ty, $engine:ty,
        $validator:path, $art_err:ty, $error:ident,
        $label:literal, $backend:path, $has_routed_experts:expr,
        |$artifact:ident, $cs:ident| $proc_body:block
    ) => {
        pub type $chat_start = $crate::TextChatStartCommon;

        pub struct $startup {
            pub generation_processor: $processor,
            pub inference_engine: $engine,
            pub engine_placement: memory_policy::placement::EnginePlacement,
        }

        #[derive(Debug, thiserror::Error)]
        pub enum $error {
            #[error("{label} artifact is invalid: {0}", label = $label)]
            Artifact(#[from] $art_err),
            #[error("{label} tokenizer cannot be used: {0}", label = $label)]
            Tokenizer(#[from] $tok_err),
            #[error("{label} model is missing tokenizer.json", label = $label)]
            MissingTokenizer,
            #[error("{label} owner thread could not start: {0}", label = $label)]
            Engine(#[from] engine_core::InferenceEngineError),
        }

        pub fn $start_fn($cs: $chat_start) -> Result<$startup, $error> {
            let $artifact =
                <$validator>::new().validate(&$cs.model_directory, $cs.maximum_output_tokens)?;
            let generation_processor = $proc_body?;
            #[cfg(feature = "direct-mlx")]
            let (inference_engine, engine_placement) = {
                let think_end_token_id = generation_processor.think_end_token_id();
                $crate::serving_shell::start_hybrid_serving_engine::<$backend>(
                    $artifact,
                    $cs,
                    think_end_token_id,
                    $has_routed_experts,
                )?
            };
            #[cfg(not(feature = "direct-mlx"))]
            let (inference_engine, engine_placement) = {
                let _ = $artifact;
                (
                    $crate::serving_shell::start_unavailable_serving_engine($cs, $label)?,
                    memory_policy::placement::EnginePlacement::CompleteResidencyFits,
                )
            };
            Ok($startup {
                generation_processor,
                inference_engine,
                engine_placement,
            })
        }
    };
}

/// Defines the owner-thread engine and execution type aliases for a family
/// implementing [`HybridServingBackend`].
#[macro_export]
macro_rules! define_hybrid_mlx_engine_aliases {
    (
        engine = $engine_ty:ident,
        execution = $exec_ty:ident,
        backend = $backend_ty:ty
    ) => {
        pub type $engine_ty = engine_core::mlx_inference_engine::MlxInferenceEngine<$exec_ty>;

        #[cfg(feature = "direct-mlx")]
        pub type $exec_ty = $crate::serving_shell::HybridTextInferenceExecution<$backend_ty>;

        #[cfg(not(feature = "direct-mlx"))]
        pub type $exec_ty = $crate::serving_shell::UnavailableInferenceExecution;
    };
}
