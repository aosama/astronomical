//! Live client visibility, cancellation, and external-API pause control
//! endpoints (#3319).

use crate::application::ApplicationState;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

#[derive(serde::Deserialize)]
pub(crate) struct ExternalApiControlRequest {
    paused: bool,
}

/// `GET /v1/clients/activity` — live active client request(s), bounded
/// metadata-only recent history, and the external-API pause flag.
pub(crate) async fn get_client_activity(
    State(application_state): State<ApplicationState>,
) -> Response {
    let worker_snapshot = application_state
        .generation_executor
        .worker_health_snapshot();
    let activity_snapshot = application_state
        .client_activity_monitor
        .snapshot(&worker_snapshot);
    Json(activity_snapshot).into_response()
}

/// `POST /v1/requests/active/cancel` — cleanly cancels the currently active
/// worker generation request (when any) and marks its activity record cancelled.
pub(crate) async fn cancel_active_request(
    State(application_state): State<ApplicationState>,
) -> Response {
    let had_tracked_active = application_state
        .client_activity_monitor
        .mark_active_requests_cancelled();
    let worker_cancelled = match application_state.worker_control.as_ref() {
        Some(worker_handle) => match worker_handle.cancel_active_request().await {
            Ok(cancelled) => cancelled,
            Err(control_error) => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(serde_json::json!({
                        "status": "unavailable",
                        "cancelled": false,
                        "message": control_error.to_string(),
                    })),
                )
                    .into_response();
            }
        },
        None => had_tracked_active,
    };
    let cancelled = worker_cancelled || had_tracked_active;
    Json(serde_json::json!({
        "status": if cancelled { "cancelled" } else { "idle" },
        "cancelled": cancelled,
    }))
    .into_response()
}

/// `POST /v1/control/external-api` — toggles the temporary external API kill
/// switch while keeping Observatory, status, and native Astronomical UI usable.
pub(crate) async fn update_external_api_control(
    State(application_state): State<ApplicationState>,
    Json(control_request): Json<ExternalApiControlRequest>,
) -> Response {
    let external_api_paused = application_state
        .client_activity_monitor
        .set_external_api_paused(control_request.paused);
    Json(serde_json::json!({
        "external_api_paused": external_api_paused,
    }))
    .into_response()
}
