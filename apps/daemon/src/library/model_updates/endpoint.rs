//! Local REST surface for checking, temporarily deferring ("Not now"), and
//! downloading verified Hugging Face model updates.

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};

use super::checker::check_installed_catalog_models_for_updates_with_adoption;
use super::store::{AvailableModelUpdate, current_unix_millis};
use crate::application::ApplicationState;
use crate::library::{DownloadEnqueueOutcome, LibraryDownloadCoordinatorError};

const MAXIMUM_UPDATE_CONTROL_BODY_BYTES: usize = 4_096;

pub(crate) fn library_model_update_routes() -> Router<ApplicationState> {
    let mutation_routes = Router::new()
        .route("/v1/library/updates/apply", post(apply_model_update))
        .route("/v1/library/updates/defer", post(defer_model_update))
        .route("/v1/library/updates/check", post(check_model_updates))
        .layer(DefaultBodyLimit::max(MAXIMUM_UPDATE_CONTROL_BODY_BYTES))
        .route_layer(axum::middleware::from_fn(
            crate::rest::loopback_browser_guard::refuse_foreign_browser_requests_except_thin_talk,
        ));
    Router::new()
        .route("/v1/library/updates", get(list_model_updates))
        .merge(mutation_routes)
}

#[derive(Debug, Serialize)]
pub(crate) struct LibraryModelUpdatesResponse {
    pub(crate) updates: Vec<AvailableModelUpdate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) last_checked_at_unix_millis: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelUpdateRevisionRequest {
    huggingface_id: String,
    revision: String,
}

#[derive(Debug, Serialize)]
struct ApplyModelUpdateResponse {
    status: &'static str,
    huggingface_id: String,
    revision: String,
}

#[derive(Debug, Serialize)]
struct DeferModelUpdateResponse {
    deferred: bool,
    huggingface_id: String,
    revision: String,
    remind_after_unix_millis: u64,
}

#[derive(Debug, Serialize)]
struct ModelUpdateErrorResponse {
    error: ModelUpdateErrorBody,
}

#[derive(Debug, Serialize)]
struct ModelUpdateErrorBody {
    code: &'static str,
    message: String,
}

async fn list_model_updates(
    State(application_state): State<ApplicationState>,
) -> Json<LibraryModelUpdatesResponse> {
    Json(build_model_updates_response(&application_state).await)
}

async fn check_model_updates(
    State(application_state): State<ApplicationState>,
) -> Json<LibraryModelUpdatesResponse> {
    if let Some(hub) = application_state.model_update_hub.as_ref() {
        let discovered_models = application_state.discovered_models_snapshot();
        let managed_models_directory = application_state
            .library_download_coordinator
            .as_ref()
            .map(|coordinator| coordinator.models_directory());
        let discovery_refresh = application_state
            .library_download_coordinator
            .as_ref()
            .map(|coordinator| coordinator.discovery_refresh());
        let _ = check_installed_catalog_models_for_updates_with_adoption(
            &application_state.download_catalog,
            &discovered_models,
            managed_models_directory,
            discovery_refresh.as_ref(),
            hub,
            &application_state.model_update_store,
            current_unix_millis(),
        )
        .await;
    }
    Json(build_model_updates_response(&application_state).await)
}

// The Err variant carries the built HTTP response once and is immediately returned.
#[allow(clippy::result_large_err)]
fn resolve_approved_update_entry(
    application_state: &ApplicationState,
    request: &ModelUpdateRevisionRequest,
) -> Result<crate::library::DownloadCatalogEntry, Response> {
    application_state
        .model_update_store
        .resolve_approved_entry(
            &application_state.download_catalog,
            &request.huggingface_id,
            &request.revision,
        )
        .ok_or_else(|| {
            error_response(
                StatusCode::NOT_FOUND,
                "model_update_not_found",
                "No verified model update matches that repository and revision.",
            )
        })
}

async fn defer_model_update(
    State(application_state): State<ApplicationState>,
    Json(request): Json<ModelUpdateRevisionRequest>,
) -> Response {
    let resolved_entry = match resolve_approved_update_entry(&application_state, &request) {
        Ok(resolved_entry) => resolved_entry,
        Err(not_found_response) => return not_found_response,
    };
    let remind_after_unix_millis = match application_state.model_update_store.defer_revision_at(
        resolved_entry.huggingface_id(),
        resolved_entry.revision(),
        current_unix_millis(),
    ) {
        Ok(remind_after_unix_millis) => remind_after_unix_millis,
        Err(io_error) => {
            tracing::warn!(error = %io_error, "could not persist model update reminder deferral");
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "deferral_failed",
                "Could not save your reminder choice for this model update.",
            );
        }
    };
    Json(DeferModelUpdateResponse {
        deferred: true,
        huggingface_id: resolved_entry.huggingface_id().to_owned(),
        revision: resolved_entry.revision().to_owned(),
        remind_after_unix_millis,
    })
    .into_response()
}

async fn apply_model_update(
    State(application_state): State<ApplicationState>,
    Json(request): Json<ModelUpdateRevisionRequest>,
) -> Response {
    let Some(download_coordinator) = application_state.library_download_coordinator.as_ref() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "download_unavailable",
            "Model downloads are not available on this server.",
        );
    };
    let resolved_entry = match resolve_approved_update_entry(&application_state, &request) {
        Ok(resolved_entry) => resolved_entry,
        Err(not_found_response) => return not_found_response,
    };
    match download_coordinator
        .start_approved_update(resolved_entry.clone())
        .await
    {
        Ok(DownloadEnqueueOutcome::Started) => (
            StatusCode::ACCEPTED,
            Json(ApplyModelUpdateResponse {
                status: "starting",
                huggingface_id: resolved_entry.huggingface_id().to_owned(),
                revision: resolved_entry.revision().to_owned(),
            }),
        )
            .into_response(),
        Ok(DownloadEnqueueOutcome::AlreadyCurrent) => Json(ApplyModelUpdateResponse {
            status: "current",
            huggingface_id: resolved_entry.huggingface_id().to_owned(),
            revision: resolved_entry.revision().to_owned(),
        })
        .into_response(),
        Ok(DownloadEnqueueOutcome::Queued { .. }) => (
            StatusCode::ACCEPTED,
            Json(ApplyModelUpdateResponse {
                status: "queued",
                huggingface_id: resolved_entry.huggingface_id().to_owned(),
                revision: resolved_entry.revision().to_owned(),
            }),
        )
            .into_response(),
        Err(LibraryDownloadCoordinatorError::LibraryBusy) => error_response(
            StatusCode::CONFLICT,
            "library_busy",
            "Another model download is already running. Wait for it to finish or pause it first.",
        ),
        Err(coordinator_error) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "update_start_failed",
            coordinator_error.to_string(),
        ),
    }
}

pub(crate) async fn build_model_updates_response(
    application_state: &ApplicationState,
) -> LibraryModelUpdatesResponse {
    let updates = collect_available_model_updates(application_state).await;
    LibraryModelUpdatesResponse {
        updates,
        last_checked_at_unix_millis: application_state
            .model_update_store
            .last_checked_at_unix_millis(),
    }
}

pub(crate) async fn collect_available_model_updates(
    application_state: &ApplicationState,
) -> Vec<AvailableModelUpdate> {
    let discovered_models = application_state.discovered_models_snapshot();
    let (validated_publications, managed_models_directory, current_job) =
        match application_state.library_download_coordinator.as_ref() {
            Some(download_coordinator) => (
                download_coordinator.validated_publications_snapshot().await,
                Some(download_coordinator.models_directory()),
                download_coordinator.current_job().await.ok().flatten(),
            ),
            None => (Default::default(), None, None),
        };
    application_state.model_update_store.available_updates(
        &application_state.download_catalog,
        &discovered_models,
        &validated_publications,
        managed_models_directory,
        current_job.as_ref(),
    )
}

fn error_response(status: StatusCode, code: &'static str, message: impl Into<String>) -> Response {
    (
        status,
        Json(ModelUpdateErrorResponse {
            error: ModelUpdateErrorBody {
                code,
                message: message.into(),
            },
        }),
    )
        .into_response()
}

#[cfg(test)]
#[path = "endpoint_tests.rs"]
mod tests;
