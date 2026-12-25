//! Observatory REST endpoints for Model Database & Knowledge Studio (`#3519`).

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path as AxumPath, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post, put},
};
use config::{DiscoveredModel, ModelCapabilities};
use model_sql_contract::schema::DatabaseSchema;
use serde::{Deserialize, Serialize};

use super::disk_schema::describe_discovered_model_schema;
use super::endpoint_execution::{
    ModelDatabaseQueryRequest, ModelDatabaseVerifyRequest, execute_live_query,
    execute_live_verification,
};
use super::pack_registry::{KnowledgePackError, KnowledgePackSummary, UpsertKnowledgeEntryRequest};
use crate::application::ApplicationState;

const MAXIMUM_MODEL_DATABASE_CONTROL_BYTES: usize = 64 * 1024;

pub(crate) fn model_database_routes() -> Router<ApplicationState> {
    let mutation_and_execution_routes = Router::new()
        .route("/v1/model-database/pack/entries", post(upsert_pack_entry))
        .route(
            "/v1/model-database/pack/entries/{record_id}",
            delete(delete_pack_entry),
        )
        .route(
            "/v1/model-database/pack/attachment",
            put(set_pack_attachment),
        )
        .route("/v1/model-database/query", post(execute_live_query))
        .route("/v1/model-database/verify", post(execute_live_verification))
        .layer(DefaultBodyLimit::max(MAXIMUM_MODEL_DATABASE_CONTROL_BYTES))
        .route_layer(axum::middleware::from_fn(
            crate::rest::loopback_browser_guard::refuse_foreign_browser_requests_except_thin_talk,
        ));
    Router::new()
        .route("/v1/model-database/models", get(list_database_models))
        .route("/v1/model-database/schema", get(get_model_schema))
        .route("/v1/model-database/pack", get(get_model_pack))
        .merge(mutation_and_execution_routes)
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct OptionalModelQuery {
    pub(super) model: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SetAttachmentRequest {
    model: Option<String>,
    attached: bool,
}

#[derive(Debug, Serialize)]
struct ModelDatabaseCatalogEntry {
    model_id: String,
    model_family: String,
    is_loaded: bool,
    model_size_bytes: u64,
    context_window: u32,
    supports_vision: bool,
    pack_summary: KnowledgePackSummary,
}

#[derive(Debug, Serialize)]
struct ModelDatabaseModelsResponse {
    ready_model_id: Option<String>,
    models: Vec<ModelDatabaseCatalogEntry>,
}

#[derive(Debug, Serialize)]
struct ModelDatabaseSchemaResponse {
    model_id: String,
    is_loaded: bool,
    pack_summary: KnowledgePackSummary,
    schema: DatabaseSchema,
}

#[derive(Debug, Serialize)]
pub(super) struct ModelDatabaseErrorResponse {
    error: ModelDatabaseErrorBody,
}

#[derive(Debug, Serialize)]
struct ModelDatabaseErrorBody {
    code: &'static str,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    conflict_record_id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    existing_value: Option<String>,
}

async fn list_database_models(
    State(application_state): State<ApplicationState>,
) -> Json<ModelDatabaseModelsResponse> {
    let health = application_state
        .generation_executor
        .worker_health_snapshot();
    let ready_id = health.ready_model_id.clone();
    let models = application_state
        .discovered_models_snapshot()
        .into_iter()
        .filter_map(|model| {
            let ModelCapabilities::Chat(chat) = &model.capabilities else {
                return None;
            };
            let is_loaded = ready_id.as_deref() == Some(model.model_id.as_str());
            let pack_summary = application_state
                .knowledge_pack_registry
                .summary_for_model(&model.model_id);
            Some(ModelDatabaseCatalogEntry {
                model_id: model.model_id,
                model_family: model.model_family.as_str().to_owned(),
                is_loaded,
                model_size_bytes: model.model_size_bytes,
                context_window: chat.context_window,
                supports_vision: chat.supports_vision,
                pack_summary,
            })
        })
        .collect();
    Json(ModelDatabaseModelsResponse {
        ready_model_id: ready_id,
        models,
    })
}

async fn get_model_schema(
    State(application_state): State<ApplicationState>,
    Query(query): Query<OptionalModelQuery>,
) -> Response {
    let target = match resolve_database_target_model(&application_state, query.model.as_deref()) {
        Ok(target) => target,
        Err(rejection) => return rejection,
    };
    let schema = describe_discovered_model_schema(&target.model);
    let pack_summary = application_state
        .knowledge_pack_registry
        .summary_for_model(&target.model.model_id);
    Json(ModelDatabaseSchemaResponse {
        model_id: target.model.model_id,
        is_loaded: target.is_loaded,
        pack_summary,
        schema,
    })
    .into_response()
}

async fn get_model_pack(
    State(application_state): State<ApplicationState>,
    Query(query): Query<OptionalModelQuery>,
) -> Response {
    let target = match resolve_database_target_model(&application_state, query.model.as_deref()) {
        Ok(target) => target,
        Err(rejection) => return rejection,
    };
    match application_state
        .knowledge_pack_registry
        .load_pack_view(&target.model.model_id, target.model.model_family.as_str())
    {
        Ok(view) => Json(view).into_response(),
        Err(err) => map_pack_error_response(err),
    }
}

async fn upsert_pack_entry(
    State(application_state): State<ApplicationState>,
    Json(request): Json<UpsertKnowledgeEntryRequest>,
) -> Response {
    let target = match resolve_database_target_model(&application_state, request.model.as_deref()) {
        Ok(target) => target,
        Err(rejection) => return rejection,
    };
    match application_state.knowledge_pack_registry.upsert_entry(
        &target.model.model_id,
        target.model.model_family.as_str(),
        &request,
    ) {
        Ok(view) => Json(view).into_response(),
        Err(err) => map_pack_error_response(err),
    }
}

async fn delete_pack_entry(
    State(application_state): State<ApplicationState>,
    AxumPath(record_id): AxumPath<u64>,
    Query(query): Query<OptionalModelQuery>,
) -> Response {
    let target = match resolve_database_target_model(&application_state, query.model.as_deref()) {
        Ok(target) => target,
        Err(rejection) => return rejection,
    };
    match application_state.knowledge_pack_registry.remove_entry(
        &target.model.model_id,
        target.model.model_family.as_str(),
        record_id,
    ) {
        Ok(view) => Json(view).into_response(),
        Err(err) => map_pack_error_response(err),
    }
}

async fn set_pack_attachment(
    State(application_state): State<ApplicationState>,
    Json(request): Json<SetAttachmentRequest>,
) -> Response {
    let target = match resolve_database_target_model(&application_state, request.model.as_deref()) {
        Ok(target) => target,
        Err(rejection) => return rejection,
    };
    match application_state.knowledge_pack_registry.set_attachment(
        &target.model.model_id,
        target.model.model_family.as_str(),
        request.attached,
    ) {
        Ok(view) => Json(view).into_response(),
        Err(err) => map_pack_error_response(err),
    }
}

pub(super) struct ResolvedDatabaseTarget {
    pub(super) model: DiscoveredModel,
    pub(super) is_loaded: bool,
}

#[allow(clippy::result_large_err)]
pub(super) fn resolve_database_target_model(
    application_state: &ApplicationState,
    requested_model: Option<&str>,
) -> Result<ResolvedDatabaseTarget, Response> {
    let health = application_state
        .generation_executor
        .worker_health_snapshot();
    let ready_id = health.ready_model_id.as_deref();
    let chat_models: Vec<DiscoveredModel> = application_state
        .discovered_models_snapshot()
        .into_iter()
        .filter(|m| matches!(m.capabilities, ModelCapabilities::Chat(_)))
        .collect();
    if let Some(requested) = requested_model.map(str::trim).filter(|s| !s.is_empty()) {
        let known_ids: Vec<&str> = chat_models.iter().map(|m| m.model_id.as_str()).collect();
        let resolved_id = config::resolve_model_id(requested, &known_ids);
        if let Some(found) = chat_models.into_iter().find(|m| m.model_id == resolved_id) {
            let is_loaded = ready_id == Some(found.model_id.as_str());
            return Ok(ResolvedDatabaseTarget {
                model: found,
                is_loaded,
            });
        }
        return Err(database_error_response(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("Chat model '{requested}' was not found in discovered models."),
        ));
    }
    if let Some(ready) = ready_id
        && let Some(found) = chat_models.iter().find(|m| m.model_id == ready).cloned()
    {
        return Ok(ResolvedDatabaseTarget {
            model: found,
            is_loaded: true,
        });
    }
    if let Some(first_chat) = chat_models.into_iter().next() {
        let is_loaded = ready_id == Some(first_chat.model_id.as_str());
        return Ok(ResolvedDatabaseTarget {
            model: first_chat,
            is_loaded,
        });
    }
    Err(database_error_response(
        StatusCode::NOT_FOUND,
        "no_chat_models_discovered",
        "No local chat models are currently installed. Download a chat model in Models first.",
    ))
}

pub(super) fn map_pack_error_response(error: KnowledgePackError) -> Response {
    match error {
        KnowledgePackError::InvalidEntry(msg) => {
            database_error_response(StatusCode::BAD_REQUEST, "invalid_entry", msg)
        }
        KnowledgePackError::UniqueConflict {
            record_id,
            subject,
            relation,
            existing_value,
        } => (
            StatusCode::CONFLICT,
            Json(ModelDatabaseErrorResponse {
                error: ModelDatabaseErrorBody {
                    code: "unique_conflict",
                    message: format!(
                        "Entry #{record_id} already records '{subject} {relation}' as '{existing_value}'."
                    ),
                    conflict_record_id: Some(record_id),
                    existing_value: Some(existing_value),
                },
            }),
        )
            .into_response(),
        KnowledgePackError::EntryNotFound(id) => database_error_response(
            StatusCode::NOT_FOUND,
            "entry_not_found",
            format!("Entry #{id} does not exist in this Knowledge Pack."),
        ),
        KnowledgePackError::Storage(msg) => {
            database_error_response(StatusCode::INTERNAL_SERVER_ERROR, "storage_error", msg)
        }
    }
}

pub(super) fn database_error_response(
    status: StatusCode,
    code: &'static str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(ModelDatabaseErrorResponse {
            error: ModelDatabaseErrorBody {
                code,
                message: message.into(),
                conflict_record_id: None,
                existing_value: None,
            },
        }),
    )
        .into_response()
}

const _: fn() = || {
    let _: Option<ModelDatabaseQueryRequest> = None;
    let _: Option<ModelDatabaseVerifyRequest> = None;
};
