//! Zero-GPU read-only REST endpoints for inspecting Qwen4's Layer-1 PLE N-gram shards and facts.

use axum::{
    Json, Router,
    extract::{Path as AxumPath, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use ngram_database_contract::WhereClause;
use qwen4_ngram_store::disk_inspector::Qwen4DiskNgramInspector;
use qwen4_ngram_store::error::Qwen4NgramStoreError;
use qwen4_ngram_store::writable_clone::WritableCloneSlot;
use serde::Deserialize;

use crate::application::ApplicationState;
use crate::rest::ngram::slot_resolver::{
    NgramExecutionHandles, NgramServiceError, list_ngram_model_slots, resolve_ngram_slot,
};

#[derive(Debug, Default, Deserialize)]
pub(crate) struct OptionalModelQuery {
    pub model: Option<String>,
}

pub(crate) fn ngram_read_routes() -> Router<ApplicationState> {
    Router::new()
        .route("/v1/ngram/models", get(get_ngram_models))
        .route("/v1/ngram/overview", get(get_ngram_overview))
        .route("/v1/ngram/shards", get(get_ngram_shards))
        .route("/v1/ngram/rows/{row_id}", get(get_ngram_row))
        .route("/v1/ngram/facts", get(get_ngram_facts))
}

pub(crate) fn resolve_request_slot(
    app_state: &ApplicationState,
    requested_model: Option<&str>,
) -> Result<(NgramExecutionHandles, WritableCloneSlot), Box<Response>> {
    let handles = NgramExecutionHandles::from_application_state(app_state);
    let slot = resolve_ngram_slot(&handles.discovered_models, requested_model)
        .map_err(|error| Box::new(service_error_response(error)))?;
    Ok((handles, slot))
}

pub(crate) fn is_slot_model_resident(app_state: &ApplicationState, model_id: &str) -> bool {
    app_state
        .generation_executor
        .worker_health_snapshot()
        .ready_model_id
        .as_deref()
        == Some(model_id)
}

async fn get_ngram_models(State(app_state): State<ApplicationState>) -> Response {
    let handles = NgramExecutionHandles::from_application_state(&app_state);
    match list_ngram_model_slots(&handles.discovered_models) {
        Ok(models) => Json(serde_json::json!({ "models": models })).into_response(),
        Err(error) => service_error_response(error),
    }
}

async fn get_ngram_overview(
    State(app_state): State<ApplicationState>,
    Query(query): Query<OptionalModelQuery>,
) -> Response {
    let (_, slot) = match resolve_request_slot(&app_state, query.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    let is_resident = is_slot_model_resident(&app_state, &slot.model_id);
    match Qwen4DiskNgramInspector::open_readonly(slot) {
        Ok(inspector) => Json(inspector.overview(is_resident)).into_response(),
        Err(store_error) => store_error_response(store_error),
    }
}

async fn get_ngram_shards(
    State(app_state): State<ApplicationState>,
    Query(query): Query<OptionalModelQuery>,
) -> Response {
    let (_, slot) = match resolve_request_slot(&app_state, query.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    let model_id = slot.model_id.clone();
    match Qwen4DiskNgramInspector::open_readonly(slot) {
        Ok(inspector) => Json(serde_json::json!({
            "model_id": model_id,
            "shards": inspector.shard_atlas(),
        }))
        .into_response(),
        Err(store_error) => store_error_response(store_error),
    }
}

async fn get_ngram_row(
    State(app_state): State<ApplicationState>,
    AxumPath(global_row_id): AxumPath<u64>,
    Query(query): Query<OptionalModelQuery>,
) -> Response {
    let (_, slot) = match resolve_request_slot(&app_state, query.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    let inspector = match Qwen4DiskNgramInspector::open_readonly(slot) {
        Ok(inspector) => inspector,
        Err(store_error) => return store_error_response(store_error),
    };
    match inspector.inspect_raw_row(global_row_id) {
        Ok(inspected) => Json(inspected).into_response(),
        Err(store_error) => store_error_response(store_error),
    }
}

async fn get_ngram_facts(
    State(app_state): State<ApplicationState>,
    Query(query): Query<OptionalModelQuery>,
) -> Response {
    let (_, slot) = match resolve_request_slot(&app_state, query.model.as_deref()) {
        Ok(resolved) => resolved,
        Err(err_resp) => return *err_resp,
    };
    let model_id = slot.model_id.clone();
    let inspector = match Qwen4DiskNgramInspector::open_readonly(slot) {
        Ok(inspector) => inspector,
        Err(store_error) => return store_error_response(store_error),
    };
    match inspector.select_verified_facts(&WhereClause::default()) {
        Ok(facts) => Json(serde_json::json!({
            "model_id": model_id,
            "facts": facts,
        }))
        .into_response(),
        Err(store_error) => store_error_response(store_error),
    }
}

pub(crate) fn service_error_parts(error: NgramServiceError) -> (StatusCode, String) {
    match error {
        NgramServiceError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
        NgramServiceError::NotFound(msg) => (StatusCode::NOT_FOUND, msg),
        NgramServiceError::Unavailable(msg) => (StatusCode::SERVICE_UNAVAILABLE, msg),
        NgramServiceError::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg),
    }
}

pub(crate) fn service_error_response(error: NgramServiceError) -> Response {
    let (status, message) = service_error_parts(error);
    (status, Json(serde_json::json!({ "error": message }))).into_response()
}

pub(crate) fn store_error_parts(error: Qwen4NgramStoreError) -> (StatusCode, String) {
    let status = match error {
        Qwen4NgramStoreError::SqlSyntax { .. }
        | Qwen4NgramStoreError::Validation { .. }
        | Qwen4NgramStoreError::RowOutOfBounds { .. } => StatusCode::BAD_REQUEST,
        Qwen4NgramStoreError::NotFound { .. }
        | Qwen4NgramStoreError::MissingModelDirectory { .. } => StatusCode::NOT_FOUND,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, error.to_string())
}

pub(crate) fn store_error_response(error: Qwen4NgramStoreError) -> Response {
    let (status, message) = store_error_parts(error);
    (status, Json(serde_json::json!({ "error": message }))).into_response()
}
