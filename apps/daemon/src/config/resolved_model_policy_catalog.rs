//! Builds the complete runtime policy catalog from resolved user configuration.
//!
//! Keeping tagged chat and image worker policy construction together ensures
//! discovery, configuration generations, and worker replacement compare the
//! same immutable execution policy.

use std::{collections::HashMap, path::Path, sync::Arc};

use config::{
    AstronomicalConfig, AstronomicalConfigError, ChatModelCapabilities, DiscoveredModel,
    ModelCapabilities, ResolvedModelConfig,
};
use ipc_protocol::{
    WorkerAutoregressiveModelConfiguration, WorkerDecisionModelConfiguration,
    WorkerEmbeddingModelConfiguration, WorkerImageGenerationModelConfiguration,
    WorkerModelConfiguration, WorkerSpeechModelConfiguration,
};

use crate::config::runtime_model_policy::{
    runtime_model_generation_defaults, worker_chunking_configuration,
};
use crate::{RuntimeModelGenerationDefaults, RuntimeModelPolicy};

/// Resolves every discovered model into the exact policy sent to the worker.
pub(super) struct ResolvedModelPolicyCatalog;

impl ResolvedModelPolicyCatalog {
    pub(super) fn resolve(
        user_config: &AstronomicalConfig,
        discovered_models: &[DiscoveredModel],
        artifact_context_windows: &HashMap<String, u32>,
        state_directory: Option<&Path>,
    ) -> Result<Arc<HashMap<String, RuntimeModelPolicy>>, AstronomicalConfigError> {
        let model_policies = discovered_models
            .iter()
            .map(|discovered_model| {
                let runtime_model_policy = match &discovered_model.capabilities {
                    ModelCapabilities::Chat(chat_capabilities) => Self::chat_policy(
                        user_config,
                        discovered_model,
                        chat_capabilities,
                        artifact_context_windows,
                        state_directory,
                    )?,
                    ModelCapabilities::ImageGeneration(_) => Self::image_policy(discovered_model),
                    ModelCapabilities::Embeddings(embedding_capabilities) => {
                        Self::embeddings_policy(discovered_model, embedding_capabilities)
                    }
                    ModelCapabilities::Decisions(decision_capabilities) => {
                        Self::decisions_policy(discovered_model, decision_capabilities)
                    }
                    ModelCapabilities::Speech(_) => Self::speech_policy(discovered_model),
                    ModelCapabilities::Transcription(_) => {
                        Self::transcription_policy(discovered_model)
                    }
                };
                Ok((discovered_model.model_id.clone(), runtime_model_policy))
            })
            .collect::<Result<HashMap<_, _>, AstronomicalConfigError>>()?;

        Ok(Arc::new(model_policies))
    }

    fn chat_policy(
        user_config: &AstronomicalConfig,
        discovered_model: &DiscoveredModel,
        chat_capabilities: &ChatModelCapabilities,
        artifact_context_windows: &HashMap<String, u32>,
        state_directory: Option<&Path>,
    ) -> Result<RuntimeModelPolicy, AstronomicalConfigError> {
        let resolved_model_config = user_config.resolved_discovered_model_config(
            &discovered_model.model_id,
            discovered_model.provider_model_id.as_deref(),
            chat_capabilities.context_window,
        )?;
        let worker_model_configuration = Self::worker_model_configuration(
            discovered_model,
            chat_capabilities,
            &resolved_model_config,
        );
        let serving_model_directory = resolve_chat_serving_directory(
            state_directory,
            &discovered_model.model_id,
            &discovered_model.model_directory,
        );

        Ok(RuntimeModelPolicy {
            model_directory: serving_model_directory,
            generation_defaults: runtime_model_generation_defaults(&resolved_model_config),
            configured_maximum_context_tokens: resolved_model_config.maximum_context_tokens(),
            default_maximum_context_tokens: artifact_context_windows
                .get(&discovered_model.model_id)
                .copied()
                .unwrap_or(chat_capabilities.context_window),
            configured_chunking_fields: resolved_model_config.configured_chunking_fields(),
            worker_model_configuration,
        })
    }

    fn worker_model_configuration(
        discovered_model: &DiscoveredModel,
        chat_capabilities: &ChatModelCapabilities,
        resolved_model_config: &ResolvedModelConfig,
    ) -> WorkerModelConfiguration {
        WorkerModelConfiguration::Autoregressive(WorkerAutoregressiveModelConfiguration {
            model_id: discovered_model.model_id.clone(),
            maximum_context_tokens: chat_capabilities.context_window,
            // Worker policy carries model capability rather than a request default.
            maximum_output_tokens: chat_capabilities.max_output_tokens,
            chunking: worker_chunking_configuration(resolved_model_config.chunking()),
        })
    }

    /// Builds a runtime policy for non-chat modalities whose chat generation
    /// defaults and context-window overrides remain inert.
    fn inert_chat_policy(
        discovered_model: &DiscoveredModel,
        worker_model_configuration: WorkerModelConfiguration,
    ) -> RuntimeModelPolicy {
        RuntimeModelPolicy {
            model_directory: discovered_model.model_directory.clone(),
            generation_defaults: RuntimeModelGenerationDefaults {
                maximum_output_tokens: 0,
                configured_maximum_output_tokens: None,
                temperature_thousandths: None,
                top_p_thousandths: None,
                repetition_penalty_thousandths: None,
            },
            configured_maximum_context_tokens: None,
            default_maximum_context_tokens: 0,
            configured_chunking_fields: Default::default(),
            worker_model_configuration,
        }
    }

    fn image_policy(discovered_model: &DiscoveredModel) -> RuntimeModelPolicy {
        // The worker classifies the folder again and refuses it unless it is
        // this image family, so the policy names the family discovery found.
        Self::inert_chat_policy(
            discovered_model,
            WorkerModelConfiguration::ImageGeneration(WorkerImageGenerationModelConfiguration {
                model_id: discovered_model.model_id.clone(),
                model_family: discovered_model.model_family.as_str().to_owned(),
                artifact_revision: discovered_model.revision.clone(),
            }),
        )
    }

    fn speech_policy(discovered_model: &DiscoveredModel) -> RuntimeModelPolicy {
        Self::inert_chat_policy(
            discovered_model,
            WorkerModelConfiguration::Speech(WorkerSpeechModelConfiguration {
                model_id: discovered_model.model_id.clone(),
                model_family: discovered_model.model_family.as_str().to_owned(),
                artifact_revision: discovered_model.revision.clone(),
            }),
        )
    }

    fn embeddings_policy(
        discovered_model: &DiscoveredModel,
        embedding_capabilities: &config::EmbeddingModelCapabilities,
    ) -> RuntimeModelPolicy {
        Self::inert_chat_policy(
            discovered_model,
            WorkerModelConfiguration::Embeddings(WorkerEmbeddingModelConfiguration {
                model_id: discovered_model.model_id.clone(),
                model_family: discovered_model.model_family.as_str().to_owned(),
                artifact_revision: discovered_model.revision.clone(),
                vector_width: embedding_capabilities.vector_width,
                maximum_input_tokens: embedding_capabilities.max_input_tokens,
            }),
        )
    }

    fn decisions_policy(
        discovered_model: &DiscoveredModel,
        decision_capabilities: &config::DecisionModelCapabilities,
    ) -> RuntimeModelPolicy {
        Self::inert_chat_policy(
            discovered_model,
            WorkerModelConfiguration::Decisions(WorkerDecisionModelConfiguration {
                model_id: discovered_model.model_id.clone(),
                model_family: discovered_model.model_family.as_str().to_owned(),
                artifact_revision: discovered_model.revision.clone(),
                maximum_tokens_per_question: decision_capabilities.maximum_tokens_per_question,
            }),
        )
    }

    fn transcription_policy(discovered_model: &DiscoveredModel) -> RuntimeModelPolicy {
        Self::inert_chat_policy(
            discovered_model,
            WorkerModelConfiguration::Transcription(
                ipc_protocol::WorkerTranscriptionModelConfiguration {
                    model_id: discovered_model.model_id.clone(),
                    model_family: discovered_model.model_family.as_str().to_owned(),
                    artifact_revision: discovered_model.revision.clone(),
                },
            ),
        )
    }
}

#[cfg(test)]
#[path = "resolved_model_policy_catalog_tests.rs"]
mod tests;

pub(crate) fn resolve_chat_serving_directory(
    state_directory: Option<&Path>,
    model_id: &str,
    base_model_directory: &Path,
) -> std::path::PathBuf {
    if let Some(state_dir) = state_directory
        && qwen4_ngram_store::config::is_qwen4_ngram_model_directory(base_model_directory)
    {
        return qwen4_ngram_store::writable_clone::effective_serving_model_directory(
            state_dir,
            model_id,
            base_model_directory,
        );
    }
    base_model_directory.to_path_buf()
}
