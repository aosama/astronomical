//! Resolves one canonical model's inherited limits, generation defaults, and chunking.

use crate::AstronomicalConfigError;
use crate::chunking_config::{ChunkingConfig, ChunkingConfigFile, ConfiguredChunkingFields};
use crate::config_document::ModelConfigFile;

/// Internal output default used when a model has no configured preference.
pub const DEFAULT_MAXIMUM_OUTPUT_TOKENS: u32 = 20_480;

/// Default reply budget when the user did not configure `maximum_output_tokens`.
///
/// Models with generous context (>= 2 * `DEFAULT_MAXIMUM_OUTPUT_TOKENS`) use
/// `DEFAULT_MAXIMUM_OUTPUT_TOKENS` (20,480). Smaller-context models (such as
/// 8,192-slot pure-ANE bundles) reserve a quarter of their context window for
/// default replies so callers that omit `max_tokens` (Thin Talk, CLI `respond`)
/// always retain three quarters of the window for the prompt rather than
/// overflowing context on every request.
#[must_use]
pub const fn default_maximum_output_tokens_for_context(
    effective_maximum_context_tokens: u32,
) -> u32 {
    let maximum_possible = effective_maximum_context_tokens.saturating_sub(1);
    if effective_maximum_context_tokens >= DEFAULT_MAXIMUM_OUTPUT_TOKENS.saturating_mul(2) {
        return if DEFAULT_MAXIMUM_OUTPUT_TOKENS < maximum_possible {
            DEFAULT_MAXIMUM_OUTPUT_TOKENS
        } else {
            maximum_possible
        };
    }
    let quarter_context = effective_maximum_context_tokens / 4;
    if quarter_context > 0 && quarter_context < maximum_possible {
        quarter_context
    } else {
        maximum_possible
    }
}

/// Complete config-owned policy after global and per-model inheritance.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedModelConfig {
    maximum_context_tokens: Option<u32>,
    maximum_output_tokens: u32,
    configured_maximum_output_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    chunking: ChunkingConfig,
    configured_chunking_fields: ConfiguredChunkingFields,
}

impl ResolvedModelConfig {
    pub(crate) fn resolve(
        model_id: &str,
        artifact_maximum_context_tokens: u32,
        global_chunking: &ChunkingConfigFile,
        configured_model: Option<&ModelConfigFile>,
    ) -> Result<Self, AstronomicalConfigError> {
        let maximum_context_tokens = configured_model
            .and_then(|model| model.limits.as_ref())
            .and_then(|limits| limits.maximum_context_tokens);
        if maximum_context_tokens
            .is_some_and(|configured| configured > artifact_maximum_context_tokens)
        {
            return Err(AstronomicalConfigError::ConfiguredContextExceedsArtifact {
                model_id: model_id.to_owned(),
                configured_maximum_context_tokens: maximum_context_tokens.unwrap_or_default(),
                artifact_maximum_context_tokens,
            });
        }
        let generation_defaults =
            configured_model.and_then(|model| model.generation_defaults.as_ref());
        let effective_maximum_context_tokens =
            maximum_context_tokens.unwrap_or(artifact_maximum_context_tokens);
        let configured_maximum_output_tokens =
            generation_defaults.and_then(|defaults| defaults.maximum_output_tokens);
        if configured_maximum_output_tokens
            .is_some_and(|configured| configured >= effective_maximum_context_tokens)
        {
            return Err(
                AstronomicalConfigError::ConfiguredOutputNotSmallerThanContext {
                    model_id: model_id.to_owned(),
                    configured_maximum_output_tokens: configured_maximum_output_tokens
                        .unwrap_or_default(),
                    effective_maximum_context_tokens,
                },
            );
        }
        let effective_chunking = ChunkingConfigFile::merged(
            global_chunking,
            configured_model.and_then(|model| model.chunking.as_ref()),
        );
        Ok(Self {
            maximum_context_tokens,
            // The internal default is policy, not an explicit user demand, so small-context
            // models leave room for prompts instead of consuming context_window - 1 by default.
            maximum_output_tokens: configured_maximum_output_tokens.unwrap_or_else(|| {
                default_maximum_output_tokens_for_context(effective_maximum_context_tokens)
            }),
            configured_maximum_output_tokens,
            temperature: generation_defaults.and_then(|defaults| defaults.temperature),
            top_p: generation_defaults.and_then(|defaults| defaults.top_p),
            repetition_penalty: generation_defaults
                .and_then(|defaults| defaults.repetition_penalty),
            chunking: ChunkingConfig::resolve(&effective_chunking)?,
            configured_chunking_fields: effective_chunking.configured_fields(),
        })
    }

    /// Returns the configured operational context ceiling, if one was supplied.
    #[must_use]
    pub const fn maximum_context_tokens(&self) -> Option<u32> {
        self.maximum_context_tokens
    }

    /// Returns the configured output default or Astronomical's internal default.
    #[must_use]
    pub const fn maximum_output_tokens(&self) -> u32 {
        self.maximum_output_tokens
    }

    /// Distinguishes a user-authored generation default from internal fallback policy.
    #[must_use]
    pub const fn has_explicit_maximum_output_tokens(&self) -> bool {
        self.configured_maximum_output_tokens.is_some()
    }

    #[must_use]
    pub const fn configured_maximum_output_tokens(&self) -> Option<u32> {
        self.configured_maximum_output_tokens
    }

    /// Returns the configured sampling temperature without inventing a default.
    #[must_use]
    pub const fn temperature(&self) -> Option<f32> {
        self.temperature
    }

    /// Returns the configured nucleus-sampling probability without inventing a default.
    #[must_use]
    pub const fn top_p(&self) -> Option<f32> {
        self.top_p
    }

    /// Returns the configured repetition penalty without inventing a default.
    ///
    /// `None` means neither the configuration nor the model artifact speaks,
    /// and the sampler keeps its neutral identity penalty of 1.0.
    #[must_use]
    pub const fn repetition_penalty(&self) -> Option<f32> {
        self.repetition_penalty
    }

    /// Returns the complete chunking policy after global and model inheritance.
    #[must_use]
    pub const fn chunking(&self) -> &ChunkingConfig {
        &self.chunking
    }

    /// Identifies each authored inherited field without labelling sibling defaults as configured.
    #[must_use]
    pub const fn configured_chunking_fields(&self) -> ConfiguredChunkingFields {
        self.configured_chunking_fields
    }
}
