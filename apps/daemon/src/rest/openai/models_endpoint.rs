use std::time::{SystemTime, UNIX_EPOCH};

use crate::application::ApplicationState;
use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use config::{DiscoveredModel, ModelCapabilities};
use ipc_protocol::WorkerModelCapabilities;
use rest_contract::{
    OpenAiDecisionModelParts, OpenAiEmbeddingModelParts, OpenAiErrorResponse,
    OpenAiImageModelParts, OpenAiModel, OpenAiModelList, OpenAiModelParts,
    OpenAiModelValidationError, OpenAiSpeechModelParts, STRUCTURED_OUTPUT_ENFORCEMENT_LOGITS_MASK,
};

const ASTRONOMICAL_MODEL_OWNER: &str = "astronomical";
const TEXT_INPUT_MODALITY: &str = "text";
const IMAGE_INPUT_MODALITY: &str = "image";
const TEXT_OUTPUT_MODALITY: &str = "text";
const IMAGE_OUTPUT_MODALITY: &str = "image";
const OPENAI_CHAT_REASONING_FORMAT: &str =
    "openai_chat_reasoning_content_and_responses_reasoning_summary_text";
const OPENAI_FUNCTION_CALL_FORMAT: &str = "openai_function_call";
const CHAT_COMPLETIONS_ENDPOINT_PATH: &str = "/v1/chat/completions";
const RESPONSES_ENDPOINT_PATH: &str = "/v1/responses";
const ANTHROPIC_MESSAGES_ENDPOINT_PATH: &str = "/v1/messages";
const IMAGE_GENERATIONS_ENDPOINT_PATH: &str = "/v1/images/generations";

/// Lists every model the daemon can currently advertise safely.
pub(crate) async fn list_models(State(application_state): State<ApplicationState>) -> Response {
    let model_advertisement_created_at_unix_seconds = current_unix_seconds();
    match advertised_models_for_application_state(
        &application_state,
        model_advertisement_created_at_unix_seconds,
    ) {
        Ok(advertised_models) => {
            Json(OpenAiModelList::from_models(advertised_models)).into_response()
        }
        Err(model_validation_error) => model_metadata_unavailable_response(model_validation_error),
    }
}

/// Returns one advertised model, resolving an optional provider prefix in its ID.
pub(crate) async fn retrieve_model(
    Path(requested_model_id): Path<String>,
    State(application_state): State<ApplicationState>,
) -> Response {
    let model_advertisement_created_at_unix_seconds = current_unix_seconds();
    let advertised_models = match advertised_models_for_application_state(
        &application_state,
        model_advertisement_created_at_unix_seconds,
    ) {
        Ok(advertised_models) => advertised_models,
        Err(model_validation_error) => {
            return model_metadata_unavailable_response(model_validation_error);
        }
    };
    let known_model_ids = advertised_models
        .iter()
        .map(OpenAiModel::id)
        .collect::<Vec<_>>();
    let resolved_model_id = config::resolve_model_id(&requested_model_id, &known_model_ids);

    match advertised_models
        .into_iter()
        .find(|advertised_model| advertised_model.id() == resolved_model_id)
    {
        Some(advertised_model) => Json(advertised_model).into_response(),
        None => model_not_found_response(),
    }
}

fn advertised_models_for_application_state(
    application_state: &ApplicationState,
    model_advertisement_created_at_unix_seconds: u64,
) -> Result<Vec<OpenAiModel>, OpenAiModelValidationError> {
    let discovered_models = application_state.discovered_models_snapshot();
    if discovered_models.is_empty() {
        let worker_health_snapshot = application_state
            .generation_executor
            .worker_health_snapshot();
        return match (
            worker_health_snapshot.status.is_ready(),
            worker_health_snapshot.ready_model_id,
            worker_health_snapshot.ready_model_capabilities,
        ) {
            (true, Some(ready_model_id), Some(ready_model_capabilities)) => {
                Ok(vec![openai_model_from_ready_worker_capabilities(
                    ready_model_id,
                    model_advertisement_created_at_unix_seconds,
                    ready_model_capabilities,
                )?])
            }
            _ => Ok(Vec::new()),
        };
    }

    discovered_models
        .iter()
        .map(|discovered_model| {
            openai_model_from_discovered_model(
                discovered_model,
                model_advertisement_created_at_unix_seconds,
            )
        })
        .collect()
}

fn openai_model_from_ready_worker_capabilities(
    ready_model_id: String,
    model_advertisement_created_at_unix_seconds: u64,
    ready_model_capabilities: WorkerModelCapabilities,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    let Some(chat_capabilities) = ready_model_capabilities.chat.clone() else {
        return openai_model_from_ready_helper_capabilities(
            ready_model_id,
            model_advertisement_created_at_unix_seconds,
            ready_model_capabilities,
        );
    };
    let reasoning_efforts = chat_capabilities
        .reasoning_efforts
        .iter()
        .map(|effort| effort.as_str().to_owned())
        .collect();
    let default_reasoning_effort = chat_capabilities
        .default_reasoning_effort
        .map(|effort| effort.as_str().to_owned());
    build_chat_openai_model(ChatOpenAiModelProjection {
        model_id: ready_model_id,
        created: model_advertisement_created_at_unix_seconds,
        context_window: chat_capabilities.context_window,
        max_input_tokens: chat_capabilities.max_input_tokens,
        max_output_tokens: chat_capabilities.max_output_tokens,
        has_vision: chat_capabilities.has_vision,
        supports_reasoning: chat_capabilities.supports_reasoning,
        reasoning_efforts,
        default_reasoning_effort,
        supports_tool_calls: chat_capabilities.supports_tool_calls,
    })
}

/// Advertises a loaded model that does not chat: a decision, speech,
/// transcription, embedding, or image model.
fn openai_model_from_ready_helper_capabilities(
    ready_model_id: String,
    model_advertisement_created_at_unix_seconds: u64,
    ready_model_capabilities: WorkerModelCapabilities,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    // Destructure exhaustively (no `..`) so adding a new capability field
    // forces this ready-worker advertisement fallback to handle it.
    let WorkerModelCapabilities {
        chat: _,
        image_generation,
        embeddings,
        decisions,
        speech,
        transcription,
    } = ready_model_capabilities;
    if let Some(decision_capabilities) = decisions {
        return openai_decision_model(
            ready_model_id,
            model_advertisement_created_at_unix_seconds,
            decision_capabilities.maximum_tokens_per_question,
        );
    }
    if let Some(speech_capabilities) = speech {
        return OpenAiModel::from_speech_parts(OpenAiSpeechModelParts {
            model_id: ready_model_id,
            created: model_advertisement_created_at_unix_seconds,
            owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
            voices: speech_capabilities.voice_names,
            default_voice: speech_capabilities.default_voice_name,
            sample_rate_hertz: speech_capabilities.sample_rate_hertz,
            supports_speed: speech_capabilities.supports_speed,
        });
    }
    if transcription.is_some() {
        return Ok(openai_transcription_model(
            ready_model_id,
            model_advertisement_created_at_unix_seconds,
        ));
    }
    openai_model_from_ready_embedding_or_image_capabilities(
        ready_model_id,
        model_advertisement_created_at_unix_seconds,
        embeddings,
        image_generation,
    )
}

/// Advertises a loaded model that neither chats nor decides: an embedding
/// model when it has a vector width, and an image model otherwise.
fn openai_model_from_ready_embedding_or_image_capabilities(
    ready_model_id: String,
    model_advertisement_created_at_unix_seconds: u64,
    embeddings: Option<ipc_protocol::WorkerEmbeddingCapabilities>,
    image_generation: Option<ipc_protocol::ImageGenerationCapabilities>,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    if let Some(embedding_capabilities) = embeddings {
        return OpenAiModel::from_embedding_parts(OpenAiEmbeddingModelParts {
            model_id: ready_model_id,
            created: model_advertisement_created_at_unix_seconds,
            owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
            vector_width: embedding_capabilities.vector_width,
            max_input_tokens: embedding_capabilities.max_input_tokens,
        });
    }
    OpenAiModel::from_image_parts(OpenAiImageModelParts {
        model_id: ready_model_id,
        created: model_advertisement_created_at_unix_seconds,
        owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
        input_modalities: vec![TEXT_INPUT_MODALITY.to_owned()],
        output_modalities: vec![IMAGE_OUTPUT_MODALITY.to_owned()],
        supported_endpoints: image_generation
            .map(|_| vec![IMAGE_GENERATIONS_ENDPOINT_PATH.to_owned()])
            .unwrap_or_default(),
    })
}

fn openai_model_from_discovered_model(
    discovered_model: &DiscoveredModel,
    model_advertisement_created_at_unix_seconds: u64,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    // Family discovery owns behavior; this layer owns only the common API shape.
    match &discovered_model.capabilities {
        ModelCapabilities::Chat(capabilities) => openai_model_from_discovered_chat_model(
            discovered_model,
            capabilities,
            model_advertisement_created_at_unix_seconds,
        ),
        ModelCapabilities::ImageGeneration(capabilities) => {
            OpenAiModel::from_image_parts(OpenAiImageModelParts {
                model_id: discovered_model.model_id.clone(),
                created: model_advertisement_created_at_unix_seconds,
                owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
                input_modalities: vec![TEXT_INPUT_MODALITY.to_owned()],
                output_modalities: vec![IMAGE_OUTPUT_MODALITY.to_owned()],
                supported_endpoints: if capabilities.supports_text_to_image {
                    vec![IMAGE_GENERATIONS_ENDPOINT_PATH.to_owned()]
                } else {
                    Vec::new()
                },
            })
        }
        ModelCapabilities::Embeddings(_)
        | ModelCapabilities::Decisions(_)
        | ModelCapabilities::Speech(_)
        | ModelCapabilities::Transcription(_) => openai_model_from_discovered_helper_model(
            discovered_model,
            model_advertisement_created_at_unix_seconds,
        ),
    }
}

/// Advertises a discovered helper model: a decision or speech model when its
/// capabilities say so, and an embedding model otherwise.
fn openai_model_from_discovered_helper_model(
    discovered_model: &DiscoveredModel,
    model_advertisement_created_at_unix_seconds: u64,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    if let Some(advertisement) = discovered_non_embedding_helper_model(
        discovered_model,
        model_advertisement_created_at_unix_seconds,
    ) {
        return advertisement;
    }
    // Anything that is not an embedding model has no vector width, and a
    // zero width fails advertisement closed instead of inventing a surface.
    let (vector_width, max_input_tokens) = match &discovered_model.capabilities {
        ModelCapabilities::Embeddings(capabilities) => {
            (capabilities.vector_width, capabilities.max_input_tokens)
        }
        _ => (0, 0),
    };
    OpenAiModel::from_embedding_parts(OpenAiEmbeddingModelParts {
        model_id: discovered_model.model_id.clone(),
        created: model_advertisement_created_at_unix_seconds,
        owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
        vector_width,
        max_input_tokens,
    })
}

/// The advertisement of a discovered decision, speech, or transcription model,
/// or `None` for an embedding model.
fn discovered_non_embedding_helper_model(
    discovered_model: &DiscoveredModel,
    model_advertisement_created_at_unix_seconds: u64,
) -> Option<Result<OpenAiModel, OpenAiModelValidationError>> {
    match &discovered_model.capabilities {
        ModelCapabilities::Decisions(capabilities) => Some(openai_decision_model(
            discovered_model.model_id.clone(),
            model_advertisement_created_at_unix_seconds,
            capabilities.maximum_tokens_per_question,
        )),
        ModelCapabilities::Speech(capabilities) => {
            Some(OpenAiModel::from_speech_parts(OpenAiSpeechModelParts {
                model_id: discovered_model.model_id.clone(),
                created: model_advertisement_created_at_unix_seconds,
                owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
                voices: capabilities.voice_names.clone(),
                default_voice: capabilities.default_voice_name.clone(),
                sample_rate_hertz: capabilities.sample_rate_hertz,
                supports_speed: capabilities.supports_speed,
            }))
        }
        ModelCapabilities::Transcription(_) => Some(Ok(openai_transcription_model(
            discovered_model.model_id.clone(),
            model_advertisement_created_at_unix_seconds,
        ))),
        _ => None,
    }
}

/// The advertisement of a transcription model, whether it is described by
/// discovery or by the worker that has it loaded.
fn openai_transcription_model(
    model_id: String,
    model_advertisement_created_at_unix_seconds: u64,
) -> OpenAiModel {
    OpenAiModel::from_transcription_parts(rest_contract::OpenAiTranscriptionModelParts {
        model_id,
        created: model_advertisement_created_at_unix_seconds,
        owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
    })
}

/// The advertisement of a decision model, whether it is described by
/// discovery or by the worker that has it loaded.
fn openai_decision_model(
    model_id: String,
    model_advertisement_created_at_unix_seconds: u64,
    maximum_tokens_per_question: u32,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    OpenAiModel::from_decision_parts(OpenAiDecisionModelParts {
        model_id,
        created: model_advertisement_created_at_unix_seconds,
        owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
        maximum_tokens_per_question,
    })
}

struct ChatOpenAiModelProjection {
    model_id: String,
    created: u64,
    context_window: u32,
    max_input_tokens: u32,
    max_output_tokens: u32,
    has_vision: bool,
    supports_reasoning: bool,
    reasoning_efforts: Vec<String>,
    default_reasoning_effort: Option<String>,
    supports_tool_calls: bool,
}

fn build_chat_openai_model(
    projection: ChatOpenAiModelProjection,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    OpenAiModel::from_parts(OpenAiModelParts {
        model_id: projection.model_id,
        created: projection.created,
        owned_by: ASTRONOMICAL_MODEL_OWNER.to_owned(),
        context_window: projection.context_window,
        max_input_tokens: projection.max_input_tokens,
        max_output_tokens: projection.max_output_tokens,
        input_modalities: input_modalities_for_model(projection.has_vision),
        output_modalities: vec![TEXT_OUTPUT_MODALITY.to_owned()],
        supports_streaming: true,
        supports_reasoning: projection.supports_reasoning,
        reasoning_format: reasoning_format_for_model(projection.supports_reasoning),
        reasoning_efforts: projection.reasoning_efforts,
        default_reasoning_effort: projection.default_reasoning_effort,
        supports_tool_calls: projection.supports_tool_calls,
        tool_call_format: tool_call_format_for_model(projection.supports_tool_calls),
        supported_endpoints: supported_generation_endpoint_paths(),
        supports_structured_outputs: true,
        structured_output_enforcement: Some(STRUCTURED_OUTPUT_ENFORCEMENT_LOGITS_MASK.to_owned()),
    })
}

fn openai_model_from_discovered_chat_model(
    discovered_model: &DiscoveredModel,
    capabilities: &config::ChatModelCapabilities,
    model_advertisement_created_at_unix_seconds: u64,
) -> Result<OpenAiModel, OpenAiModelValidationError> {
    let reasoning_efforts = capabilities
        .reasoning_efforts
        .iter()
        .map(|effort| effort.as_str().to_owned())
        .collect();
    let default_reasoning_effort = capabilities
        .default_reasoning_effort
        .map(|effort| effort.as_str().to_owned());
    build_chat_openai_model(ChatOpenAiModelProjection {
        model_id: discovered_model.model_id.clone(),
        created: model_advertisement_created_at_unix_seconds,
        context_window: capabilities.context_window,
        max_input_tokens: capabilities.max_input_tokens,
        max_output_tokens: capabilities.max_output_tokens,
        has_vision: capabilities.supports_vision,
        supports_reasoning: capabilities.supports_reasoning,
        reasoning_efforts,
        default_reasoning_effort,
        supports_tool_calls: capabilities.supports_tool_calls,
    })
}

fn input_modalities_for_model(has_vision: bool) -> Vec<String> {
    let mut input_modalities = vec![TEXT_INPUT_MODALITY.to_owned()];
    if has_vision {
        input_modalities.push(IMAGE_INPUT_MODALITY.to_owned());
    }
    input_modalities
}

fn reasoning_format_for_model(supports_reasoning: bool) -> Option<String> {
    supports_reasoning.then(|| OPENAI_CHAT_REASONING_FORMAT.to_owned())
}

fn tool_call_format_for_model(supports_tool_calls: bool) -> Option<String> {
    supports_tool_calls.then(|| OPENAI_FUNCTION_CALL_FORMAT.to_owned())
}

fn supported_generation_endpoint_paths() -> Vec<String> {
    vec![
        CHAT_COMPLETIONS_ENDPOINT_PATH.to_owned(),
        RESPONSES_ENDPOINT_PATH.to_owned(),
        ANTHROPIC_MESSAGES_ENDPOINT_PATH.to_owned(),
    ]
}

fn current_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration_since_epoch| duration_since_epoch.as_secs())
        .unwrap_or_default()
}

fn model_metadata_unavailable_response(
    model_validation_error: OpenAiModelValidationError,
) -> Response {
    tracing::error!(
        error = %model_validation_error,
        "refusing to advertise internally inconsistent model metadata"
    );
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(OpenAiErrorResponse::service_unavailable(
            "model capability metadata is unavailable",
            Some("model_metadata_unavailable"),
        )),
    )
        .into_response()
}

fn model_not_found_response() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(OpenAiErrorResponse::invalid_request(
            "model is not loaded by the local worker",
            Some("model"),
            Some("model_not_found"),
        )),
    )
        .into_response()
}
