use std::collections::HashSet;

use crate::anthropic_model_listing::{AnthropicModelIdentity, AnthropicModelListPage};
use serde::Serialize;
use thiserror::Error;

/// Validated input used to construct one OpenAI-compatible model description.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiModelParts {
    /// Model identifier advertised by the local server.
    pub model_id: String,
    /// Unix timestamp associated with this server's model advertisement.
    pub created: u64,
    /// Local owner label for the advertised model.
    pub owned_by: String,
    /// Total prompt plus generation position capacity of the model.
    pub context_window: u32,
    /// Maximum prompt tokens a client may send when reserving the minimum
    /// generation position. Request admission applies the selected output budget.
    pub max_input_tokens: u32,
    /// Maximum output tokens a client may request when the prompt leaves enough
    /// positions. This is independent from the maximum prompt length.
    pub max_output_tokens: u32,
    /// Modalities accepted in request input.
    pub input_modalities: Vec<String>,
    /// Modalities emitted in response output.
    pub output_modalities: Vec<String>,
    /// Whether the advertised generation endpoints support streaming.
    pub supports_streaming: bool,
    /// Whether the model emits reasoning separately from visible assistant text.
    pub supports_reasoning: bool,
    /// Public wire format used when reasoning is supported.
    pub reasoning_format: Option<String>,
    /// Ordered native reasoning-effort levels trained into the model family
    /// (for example, `["off", "low", "high", "xhigh"]`). Empty when the model
    /// has no native effort levels.
    pub reasoning_efforts: Vec<String>,
    /// Native default reasoning-effort level when a request omits one; present
    /// if and only if `reasoning_efforts` is non-empty.
    pub default_reasoning_effort: Option<String>,
    /// Whether the model emits validated function calls.
    pub supports_tool_calls: bool,
    /// Public wire format used when function calls are supported.
    pub tool_call_format: Option<String>,
    /// Generation endpoints supported by this model.
    pub supported_endpoints: Vec<String>,
    /// Whether Chat Completions and Responses accept `response_format`.
    pub supports_structured_outputs: bool,
    /// How structured output is enforced, when supported.
    pub structured_output_enforcement: Option<String>,
}

/// Capability metadata for an image-output model without autoregressive token limits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiImageModelParts {
    /// Model identifier advertised by the local server.
    pub model_id: String,
    /// Unix timestamp associated with this server's model advertisement.
    pub created: u64,
    /// Local owner label for the advertised model.
    pub owned_by: String,
    /// Modalities accepted in request input.
    pub input_modalities: Vec<String>,
    /// Modalities emitted in response output.
    pub output_modalities: Vec<String>,
    /// Generation endpoints supported by this model.
    pub supported_endpoints: Vec<String>,
}

impl OpenAiModelParts {
    /// Validates relationships that must hold between advertised model capabilities.
    pub fn validate(&self) -> Result<(), OpenAiModelValidationError> {
        if self.context_window == 0 {
            return Err(OpenAiModelValidationError::ContextWindowMustBePositive);
        }
        if self.max_input_tokens >= self.context_window {
            return Err(
                OpenAiModelValidationError::InputTokenBudgetMustLeaveGenerationPosition {
                    max_input_tokens: self.max_input_tokens,
                    context_window: self.context_window,
                },
            );
        }
        if self.max_output_tokens >= self.context_window {
            return Err(
                OpenAiModelValidationError::OutputTokenBudgetMustLeavePromptPosition {
                    max_output_tokens: self.max_output_tokens,
                    context_window: self.context_window,
                },
            );
        }
        if !self
            .input_modalities
            .iter()
            .any(|modality| modality == "text")
        {
            return Err(OpenAiModelValidationError::InputModalitiesMustContainText);
        }
        if !self
            .output_modalities
            .iter()
            .any(|modality| modality == "text")
        {
            return Err(OpenAiModelValidationError::OutputModalitiesMustContainText);
        }
        self.validate_reasoning()?;
        if self.supports_tool_calls != self.tool_call_format.is_some() {
            return Err(OpenAiModelValidationError::ToolCallFormatMustMatchSupport);
        }
        if self.supports_structured_outputs != self.structured_output_enforcement.is_some() {
            return Err(OpenAiModelValidationError::StructuredOutputEnforcementMustMatchSupport);
        }
        if self.supported_endpoints.is_empty() {
            return Err(OpenAiModelValidationError::SupportedEndpointsMustNotBeEmpty);
        }
        Ok(())
    }

    /// Validates reasoning format and native reasoning-effort metadata together.
    fn validate_reasoning(&self) -> Result<(), OpenAiModelValidationError> {
        if self.supports_reasoning != self.reasoning_format.is_some() {
            return Err(OpenAiModelValidationError::ReasoningFormatMustMatchSupport);
        }
        validate_reasoning_efforts(
            self.supports_reasoning,
            &self.reasoning_efforts,
            self.default_reasoning_effort.as_deref(),
        )
    }
}

/// Rejection reason for internally inconsistent advertised model capabilities.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum OpenAiModelValidationError {
    /// A model must have at least one context position.
    #[error("context window must be positive")]
    ContextWindowMustBePositive,
    /// The advertised prompt budget must leave one position for generation.
    #[error(
        "maximum input tokens {max_input_tokens} must be smaller than context window {context_window}"
    )]
    InputTokenBudgetMustLeaveGenerationPosition {
        max_input_tokens: u32,
        context_window: u32,
    },
    /// The advertised output budget must leave one position for prompt input.
    #[error(
        "maximum output tokens {max_output_tokens} must be smaller than context window {context_window}"
    )]
    OutputTokenBudgetMustLeavePromptPosition {
        max_output_tokens: u32,
        context_window: u32,
    },
    /// Input must always support text for the current API contract.
    #[error("input modalities must contain text")]
    InputModalitiesMustContainText,
    /// Output must always support text for the current API contract.
    #[error("output modalities must contain text")]
    OutputModalitiesMustContainText,
    /// Image generation must advertise its image result modality.
    #[error("image model output modalities must contain image")]
    ImageOutputModalitiesMustContainImage,
    /// A reasoning format must be present exactly when reasoning is supported.
    #[error("reasoning format must be present exactly when reasoning is supported")]
    ReasoningFormatMustMatchSupport,
    /// Native reasoning-effort levels cannot be advertised without reasoning support.
    #[error("reasoning_efforts cannot be advertised when supports_reasoning is false")]
    ReasoningEffortsRequireReasoningSupport,
    /// Every advertised reasoning-effort label must be non-empty.
    #[error("reasoning_efforts entries must be non-empty")]
    ReasoningEffortMustBeNonEmpty,
    /// Advertised reasoning-effort labels must be unique.
    #[error("reasoning_efforts contains duplicate entry '{reasoning_effort}'")]
    DuplicateReasoningEffort { reasoning_effort: String },
    /// Default reasoning effort must be present and listed in `reasoning_efforts`
    /// exactly when `reasoning_efforts` is non-empty.
    #[error(
        "default_reasoning_effort must be present and listed in reasoning_efforts exactly when reasoning_efforts is non-empty"
    )]
    InvalidReasoningEffortDefault,
    /// A tool-call format must be present exactly when tool calling is supported.
    #[error("tool-call format must be present exactly when tool calling is supported")]
    ToolCallFormatMustMatchSupport,
    /// At least one generation endpoint must be advertised.
    #[error("supported endpoints must not be empty")]
    SupportedEndpointsMustNotBeEmpty,
    /// A loaded embedding artifact must report a positive vector width.
    #[error("embedding vector width must be positive")]
    EmbeddingVectorWidthMustBePositive,
    /// A decision model must report how many tokens one question may occupy.
    #[error("decision model token limit per question must be positive")]
    DecisionTokenLimitMustBePositive,
    /// A speech model's default voice must be one of its voices.
    #[error("speech model default voice must be one of its voices")]
    SpeechDefaultVoiceMissing,
    /// A loaded embedding artifact must report a positive input budget.
    #[error("embedding input token budget must be positive")]
    EmbeddingInputBudgetMustBePositive,
    /// Structured-output enforcement must be present exactly when structured outputs are supported.
    #[error(
        "structured-output enforcement must be present exactly when structured outputs are supported"
    )]
    StructuredOutputEnforcementMustMatchSupport,
}

/// The `/v1/models` listing of the exact models ready in the local worker,
/// readable by OpenAI-protocol and Anthropic-protocol clients alike: the
/// OpenAI fields and the Anthropic pagination fields share one document.
/// Models keep discovery order rather than Anthropic's newest-first order,
/// because a local listing has no release history to sort by.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiModelList {
    #[serde(rename = "object")]
    object_kind: &'static str,
    data: Vec<OpenAiModel>,
    /// Anthropic pagination fields, so Anthropic-protocol clients read the
    /// same listing.
    #[serde(flatten)]
    anthropic_page: AnthropicModelListPage,
}

impl OpenAiModelList {
    /// Builds an empty response while no local worker can safely advertise a model.
    #[must_use]
    pub fn empty() -> Self {
        Self::from_models(Vec::new())
    }

    /// Builds a one-model response from validated model capabilities.
    pub fn single_model(model_parts: OpenAiModelParts) -> Result<Self, OpenAiModelValidationError> {
        Ok(Self::from_models(vec![OpenAiModel::from_parts(
            model_parts,
        )?]))
    }

    /// Builds a multi-model response listing all discovered models.
    #[must_use]
    pub fn from_models(models: Vec<OpenAiModel>) -> Self {
        let anthropic_page = AnthropicModelListPage::for_model_ids(
            models.first().map(OpenAiModel::id),
            models.last().map(OpenAiModel::id),
        );
        Self {
            object_kind: "list",
            data: models,
            anthropic_page,
        }
    }
}

/// One model of the `/v1/models` listing, carrying the OpenAI model fields
/// and the Anthropic model fields side by side.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiModel {
    id: String,
    #[serde(rename = "object")]
    object_kind: &'static str,
    created: u64,
    owned_by: String,
    /// Total prompt plus generation position capacity of the loaded model.
    #[serde(skip_serializing_if = "Option::is_none")]
    context_window: Option<u32>,
    /// Independent maximum prompt length when one generation position remains.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_input_tokens: Option<u32>,
    /// Independent per-request output-token ceiling.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    /// Input modalities accepted by the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    input_modalities: Option<Vec<String>>,
    /// Output modalities emitted by the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    output_modalities: Option<Vec<String>>,
    /// Whether the worker supports SSE streaming.
    #[serde(skip_serializing_if = "Option::is_none")]
    supports_streaming: Option<bool>,
    /// Whether the worker emits reasoning separately from assistant-visible text.
    #[serde(skip_serializing_if = "Option::is_none")]
    supports_reasoning: Option<bool>,
    /// Public wire format for separately emitted reasoning.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_format: Option<String>,
    /// Ordered native reasoning-effort levels trained into the model family.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_efforts: Option<Vec<String>>,
    /// Native default reasoning-effort level when a request omits one.
    #[serde(skip_serializing_if = "Option::is_none")]
    default_reasoning_effort: Option<String>,
    /// Whether the worker emits complete validated function calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    supports_tool_calls: Option<bool>,
    /// Public wire format for model-generated function calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_format: Option<String>,
    /// Generation endpoints that support this model.
    #[serde(skip_serializing_if = "Option::is_none")]
    supported_endpoints: Option<Vec<String>>,
    /// Whether Chat Completions and Responses accept `response_format`.
    #[serde(skip_serializing_if = "Option::is_none")]
    supports_structured_outputs: Option<bool>,
    /// How structured output is enforced when supported (for example, `logits_mask`).
    #[serde(skip_serializing_if = "Option::is_none")]
    structured_output_enforcement: Option<String>,
    /// What a speech model offers; absent for every other kind of model.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    speech: Option<OpenAiSpeechModelDetails>,
    /// Anthropic model fields, so Anthropic-protocol clients read the same
    /// model object.
    #[serde(flatten)]
    anthropic_identity: AnthropicModelIdentity,
}

impl OpenAiModel {
    /// Returns the exact model identifier advertised through the REST API.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Builds one model entry from validated advertised model capabilities.
    pub fn from_parts(model_parts: OpenAiModelParts) -> Result<Self, OpenAiModelValidationError> {
        model_parts.validate()?;
        let anthropic_identity =
            AnthropicModelIdentity::for_model(&model_parts.model_id, model_parts.created);
        Ok(Self {
            id: model_parts.model_id,
            object_kind: "model",
            created: model_parts.created,
            owned_by: model_parts.owned_by,
            context_window: Some(model_parts.context_window),
            max_input_tokens: Some(model_parts.max_input_tokens),
            max_output_tokens: Some(model_parts.max_output_tokens),
            input_modalities: Some(model_parts.input_modalities),
            output_modalities: Some(model_parts.output_modalities),
            supports_streaming: Some(model_parts.supports_streaming),
            supports_reasoning: Some(model_parts.supports_reasoning),
            reasoning_format: model_parts.reasoning_format,
            reasoning_efforts: (!model_parts.reasoning_efforts.is_empty())
                .then_some(model_parts.reasoning_efforts),
            default_reasoning_effort: model_parts.default_reasoning_effort,
            supports_tool_calls: Some(model_parts.supports_tool_calls),
            tool_call_format: model_parts.tool_call_format,
            supported_endpoints: Some(model_parts.supported_endpoints),
            supports_structured_outputs: Some(model_parts.supports_structured_outputs),
            structured_output_enforcement: model_parts.structured_output_enforcement,
            speech: None,
            anthropic_identity,
        })
    }

    /// Builds one non-streaming image model without fabricating token-generation limits.
    pub fn from_image_parts(
        image_model_parts: OpenAiImageModelParts,
    ) -> Result<Self, OpenAiModelValidationError> {
        if !image_model_parts
            .input_modalities
            .iter()
            .any(|modality| modality == "text")
        {
            return Err(OpenAiModelValidationError::InputModalitiesMustContainText);
        }
        if !image_model_parts
            .output_modalities
            .iter()
            .any(|modality| modality == "image")
        {
            return Err(OpenAiModelValidationError::ImageOutputModalitiesMustContainImage);
        }
        if image_model_parts.supported_endpoints.is_empty() {
            return Err(OpenAiModelValidationError::SupportedEndpointsMustNotBeEmpty);
        }

        let anthropic_identity = AnthropicModelIdentity::for_model(
            &image_model_parts.model_id,
            image_model_parts.created,
        );
        Ok(Self {
            id: image_model_parts.model_id,
            object_kind: "model",
            created: image_model_parts.created,
            owned_by: image_model_parts.owned_by,
            context_window: None,
            max_input_tokens: None,
            max_output_tokens: None,
            input_modalities: Some(image_model_parts.input_modalities),
            output_modalities: Some(image_model_parts.output_modalities),
            supports_streaming: Some(false),
            supports_reasoning: Some(false),
            reasoning_format: None,
            reasoning_efforts: None,
            default_reasoning_effort: None,
            supports_tool_calls: Some(false),
            tool_call_format: None,
            supported_endpoints: Some(image_model_parts.supported_endpoints),
            supports_structured_outputs: Some(false),
            structured_output_enforcement: None,
            speech: None,
            anthropic_identity,
        })
    }

    /// Builds one non-streaming embedding model without fabricating token limits.
    pub fn from_embedding_parts(
        embedding_model_parts: OpenAiEmbeddingModelParts,
    ) -> Result<Self, OpenAiModelValidationError> {
        if embedding_model_parts.vector_width == 0 {
            return Err(OpenAiModelValidationError::EmbeddingVectorWidthMustBePositive);
        }
        if embedding_model_parts.max_input_tokens == 0 {
            return Err(OpenAiModelValidationError::EmbeddingInputBudgetMustBePositive);
        }

        let anthropic_identity = AnthropicModelIdentity::for_model(
            &embedding_model_parts.model_id,
            embedding_model_parts.created,
        );
        Ok(Self {
            id: embedding_model_parts.model_id,
            object_kind: "model",
            created: embedding_model_parts.created,
            owned_by: embedding_model_parts.owned_by,
            context_window: None,
            max_input_tokens: None,
            max_output_tokens: None,
            input_modalities: Some(vec!["text".to_owned()]),
            output_modalities: Some(vec!["embedding".to_owned()]),
            supports_streaming: Some(false),
            supports_reasoning: Some(false),
            reasoning_format: None,
            reasoning_efforts: None,
            default_reasoning_effort: None,
            supports_tool_calls: Some(false),
            tool_call_format: None,
            supported_endpoints: Some(vec!["/v1/embeddings".to_owned()]),
            supports_structured_outputs: Some(false),
            structured_output_enforcement: None,
            speech: None,
            anthropic_identity,
        })
    }

    /// Builds one decision model: it answers typed questions and generates
    /// no text, so it carries no context window or output limit. Its
    /// per-question token limit is reported as `max_input_tokens`.
    pub fn from_decision_parts(
        decision_model_parts: OpenAiDecisionModelParts,
    ) -> Result<Self, OpenAiModelValidationError> {
        if decision_model_parts.maximum_tokens_per_question == 0 {
            return Err(OpenAiModelValidationError::DecisionTokenLimitMustBePositive);
        }
        let anthropic_identity = AnthropicModelIdentity::for_model(
            &decision_model_parts.model_id,
            decision_model_parts.created,
        );
        Ok(Self {
            id: decision_model_parts.model_id,
            object_kind: "model",
            created: decision_model_parts.created,
            owned_by: decision_model_parts.owned_by,
            context_window: None,
            max_input_tokens: Some(decision_model_parts.maximum_tokens_per_question),
            max_output_tokens: None,
            input_modalities: Some(vec!["text".to_owned()]),
            output_modalities: Some(vec![DECISION_OUTPUT_MODALITY.to_owned()]),
            supports_streaming: Some(false),
            supports_reasoning: Some(false),
            reasoning_format: None,
            reasoning_efforts: None,
            default_reasoning_effort: None,
            supports_tool_calls: Some(false),
            tool_call_format: None,
            supported_endpoints: Some(vec![SYSTEM_ONE_ENDPOINT_PATH.to_owned()]),
            supports_structured_outputs: Some(false),
            structured_output_enforcement: None,
            speech: None,
            anthropic_identity,
        })
    }
}

impl OpenAiModel {
    /// Builds one speech model: it reads text aloud and generates no text,
    /// so it carries no token limits; its voices and pace are listed instead.
    pub fn from_speech_parts(
        speech_model_parts: OpenAiSpeechModelParts,
    ) -> Result<Self, OpenAiModelValidationError> {
        if !speech_model_parts
            .voices
            .contains(&speech_model_parts.default_voice)
        {
            return Err(OpenAiModelValidationError::SpeechDefaultVoiceMissing);
        }
        let anthropic_identity = AnthropicModelIdentity::for_model(
            &speech_model_parts.model_id,
            speech_model_parts.created,
        );
        Ok(Self {
            id: speech_model_parts.model_id,
            object_kind: "model",
            created: speech_model_parts.created,
            owned_by: speech_model_parts.owned_by,
            context_window: None,
            max_input_tokens: None,
            max_output_tokens: None,
            input_modalities: Some(vec!["text".to_owned()]),
            output_modalities: Some(vec![AUDIO_OUTPUT_MODALITY.to_owned()]),
            supports_streaming: Some(false),
            supports_reasoning: Some(false),
            reasoning_format: None,
            reasoning_efforts: None,
            default_reasoning_effort: None,
            supports_tool_calls: Some(false),
            tool_call_format: None,
            supported_endpoints: Some(vec![AUDIO_SPEECH_ENDPOINT_PATH.to_owned()]),
            supports_structured_outputs: Some(false),
            structured_output_enforcement: None,
            speech: Some(OpenAiSpeechModelDetails {
                voices: speech_model_parts.voices,
                default_voice: speech_model_parts.default_voice,
                sample_rate_hertz: speech_model_parts.sample_rate_hertz,
                supports_speed: speech_model_parts.supports_speed,
                response_formats: vec!["wav".to_owned(), "pcm".to_owned()],
            }),
            anthropic_identity,
        })
    }

    /// Builds one speech-recognition model: it transcribes audio into text
    /// through `POST /v1/audio/transcriptions`.
    pub fn from_transcription_parts(transcription_parts: OpenAiTranscriptionModelParts) -> Self {
        let anthropic_identity = AnthropicModelIdentity::for_model(
            &transcription_parts.model_id,
            transcription_parts.created,
        );
        Self {
            id: transcription_parts.model_id,
            object_kind: "model",
            created: transcription_parts.created,
            owned_by: transcription_parts.owned_by,
            context_window: None,
            max_input_tokens: None,
            max_output_tokens: None,
            input_modalities: Some(vec![AUDIO_OUTPUT_MODALITY.to_owned()]),
            output_modalities: Some(vec!["text".to_owned()]),
            supports_streaming: Some(false),
            supports_reasoning: Some(false),
            reasoning_format: None,
            reasoning_efforts: None,
            default_reasoning_effort: None,
            supports_tool_calls: Some(false),
            tool_call_format: None,
            supported_endpoints: Some(vec![AUDIO_TRANSCRIPTIONS_ENDPOINT_PATH.to_owned()]),
            supports_structured_outputs: Some(false),
            structured_output_enforcement: None,
            speech: None,
            anthropic_identity,
        }
    }
}

/// Validates that advertised native reasoning-effort levels are non-empty,
/// unique, paired with reasoning support, and carry a default within the set.
fn validate_reasoning_efforts(
    supports_reasoning: bool,
    reasoning_efforts: &[String],
    default_reasoning_effort: Option<&str>,
) -> Result<(), OpenAiModelValidationError> {
    if reasoning_efforts.is_empty() {
        if default_reasoning_effort.is_some() {
            return Err(OpenAiModelValidationError::InvalidReasoningEffortDefault);
        }
        return Ok(());
    }
    if !supports_reasoning {
        return Err(OpenAiModelValidationError::ReasoningEffortsRequireReasoningSupport);
    }
    let mut seen_efforts = HashSet::with_capacity(reasoning_efforts.len());
    for reasoning_effort in reasoning_efforts {
        if reasoning_effort.trim().is_empty() {
            return Err(OpenAiModelValidationError::ReasoningEffortMustBeNonEmpty);
        }
        if !seen_efforts.insert(reasoning_effort.as_str()) {
            return Err(OpenAiModelValidationError::DuplicateReasoningEffort {
                reasoning_effort: reasoning_effort.clone(),
            });
        }
    }
    match default_reasoning_effort {
        Some(default_effort) if seen_efforts.contains(default_effort) => Ok(()),
        _ => Err(OpenAiModelValidationError::InvalidReasoningEffortDefault),
    }
}

/// The path of the speech endpoint, in the OpenAI request shape.
pub const AUDIO_SPEECH_ENDPOINT_PATH: &str = "/v1/audio/speech";
/// The path of the speech-to-text endpoint, in the OpenAI request shape.
pub const AUDIO_TRANSCRIPTIONS_ENDPOINT_PATH: &str = "/v1/audio/transcriptions";
/// What a speech model produces (and a transcription model consumes).
pub const AUDIO_OUTPUT_MODALITY: &str = "audio";

/// Capability metadata for a speech-recognition model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiTranscriptionModelParts {
    pub model_id: String,
    pub created: u64,
    pub owned_by: String,
}

/// What a speech model offers, as `/v1/models` lists it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct OpenAiSpeechModelDetails {
    /// The names the request's `voice` accepts.
    voices: Vec<String>,
    /// The voice a request without `voice` is spoken in.
    default_voice: String,
    /// The rate of the samples every response format carries.
    sample_rate_hertz: u32,
    /// Whether `speed` may be other than 1.0.
    supports_speed: bool,
    /// The `response_format` values accepted.
    response_formats: Vec<String>,
}

/// Capability metadata for a speech model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiSpeechModelParts {
    /// Model identifier advertised by the local server.
    pub model_id: String,
    /// Unix timestamp associated with this server's model advertisement.
    pub created: u64,
    /// Local owner label for the advertised model.
    pub owned_by: String,
    pub voices: Vec<String>,
    pub default_voice: String,
    pub sample_rate_hertz: u32,
    pub supports_speed: bool,
}

/// The path of the decisions endpoint, in the System One request shape.
pub const SYSTEM_ONE_ENDPOINT_PATH: &str = "/v1/systemone";
/// What a decision model produces: typed answers with probabilities.
pub const DECISION_OUTPUT_MODALITY: &str = "decision";

/// Capability metadata for a decision model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiDecisionModelParts {
    /// Model identifier advertised by the local server.
    pub model_id: String,
    /// Unix timestamp associated with this server's model advertisement.
    pub created: u64,
    /// Local owner label for the advertised model.
    pub owned_by: String,
    /// The longest sequence one question may occupy.
    pub maximum_tokens_per_question: u32,
}

/// Capability metadata for an embedding model without autoregressive token limits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiEmbeddingModelParts {
    /// Model identifier advertised by the local server.
    pub model_id: String,
    /// Unix timestamp associated with this server's model advertisement.
    pub created: u64,
    /// Local owner label for the advertised model.
    pub owned_by: String,
    /// Native vector width returned by the loaded embedding artifact.
    pub vector_width: u32,
    /// Maximum accepted prompt tokens per embedding input.
    pub max_input_tokens: u32,
}

mod error_response;
pub use error_response::{OpenAiError, OpenAiErrorResponse};

#[cfg(test)]
mod tests;
