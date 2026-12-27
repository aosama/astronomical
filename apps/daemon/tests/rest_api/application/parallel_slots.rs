//! REST status contracts for `parallel_slots` multi-slot serving telemetry (#3093).

use astronomical_daemon::build_application;
use axum::http::StatusCode;
use ipc_protocol::ParallelSlotsStatus;
use serde_json::json;

use crate::rest_api::http_exchange_fixtures::{get_response, read_json_body};
use crate::support::ScriptedExecutor;

#[tokio::test]
async fn should_expose_parallel_slots_telemetry_on_status_when_reported() {
    let mut executor = ScriptedExecutor::ready(Vec::new());
    executor.health_snapshot.parallel_slots = Some(ParallelSlotsStatus {
        admitted_slots: 4,
        requested_slots: Some(4),
        active_slots: 2,
        decoding_slots: 1,
        prefilling_slots: 1,
        retained_session_count: 2,
        protected_slot_zero_tokens: Some(4_096),
        clamp_reason: None,
    });
    let application = build_application(executor);

    let status_response = get_response(&application, "/v1/status").await;
    assert_eq!(status_response.status(), StatusCode::OK);
    let status_json = read_json_body(status_response, 128 * 1024).await;

    assert_eq!(
        status_json["parallel_slots"],
        json!({
            "admitted_slots": 4,
            "requested_slots": 4,
            "active_slots": 2,
            "decoding_slots": 1,
            "prefilling_slots": 1,
            "retained_session_count": 2,
            "protected_slot_zero_tokens": 4096,
            "clamp_reason": null,
        })
    );
}

#[tokio::test]
async fn should_report_null_parallel_slots_on_status_when_model_has_no_slot_report() {
    let application = build_application(ScriptedExecutor::ready(Vec::new()));

    let status_response = get_response(&application, "/v1/status").await;
    assert_eq!(status_response.status(), StatusCode::OK);
    let status_json = read_json_body(status_response, 128 * 1024).await;

    assert_eq!(status_json["parallel_slots"], json!(null));
}
