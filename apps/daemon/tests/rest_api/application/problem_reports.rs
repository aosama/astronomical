//! The problem report endpoints as the chat app calls them, and the proof
//! that the endpoints which used to send something are gone.

use astronomical_daemon::build_application;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::Value;
use tower::ServiceExt;

use crate::rest_api::http_exchange_fixtures::get_response;
use crate::support::ScriptedExecutor;

async fn status_of(method: &str, request_path: &str) -> StatusCode {
    build_application(ScriptedExecutor::ready(Vec::new()))
        .oneshot(
            Request::builder()
                .method(method)
                .uri(request_path)
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .expect("the request should be valid"),
        )
        .await
        .expect("the application should answer")
        .status()
}

#[tokio::test]
async fn should_list_no_waiting_reports_and_nothing_else_when_nothing_failed() {
    let application = build_application(ScriptedExecutor::ready(Vec::new()));
    let response = get_response(&application, "/v1/problem-reports").await;
    assert_eq!(response.status(), StatusCode::OK);
    let response_body = to_bytes(response.into_body(), 16 * 1_024)
        .await
        .expect("the body should be readable");
    let listing: Value = serde_json::from_slice(&response_body).expect("the body should be JSON");
    assert_eq!(listing, serde_json::json!({ "waiting": [] }));
}

#[tokio::test]
async fn should_answer_not_found_when_dismissing_a_report_that_never_waited() {
    assert_eq!(
        status_of("POST", "/v1/problem-reports/41/dismiss").await,
        StatusCode::NOT_FOUND
    );
}

/// Sending a report, the daily count and the sharing choices were removed
/// with the hosted error service; none of their routes may answer.
#[tokio::test]
async fn should_have_no_route_that_sends_a_report_counts_this_mac_or_stores_a_sharing_choice() {
    for (method, retired_path) in [
        ("POST", "/v1/problem-reports/1/send"),
        ("POST", "/v1/problem-reports/1/decline"),
        ("GET", "/v1/daily-count"),
        ("PUT", "/v1/config/sharing"),
    ] {
        let retired_status = status_of(method, retired_path).await;
        assert!(
            retired_status == StatusCode::NOT_FOUND
                || retired_status == StatusCode::METHOD_NOT_ALLOWED,
            "{method} {retired_path} answered {retired_status}"
        );
    }
}
