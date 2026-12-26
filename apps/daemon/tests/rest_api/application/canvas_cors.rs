//! REST coverage for the Thin Talk canvas CORS policy: which origins a
//! browser may call the daemon from. Preflight requests go through the full
//! router, so the policy is checked with the outer loopback `Host` guard and
//! tower-http layer together rather than as the predicate reads alone.

use axum::{
    body::{Body, to_bytes},
    http::{Method, Request, Response, StatusCode, header},
};
use tower::ServiceExt;

use crate::support::ScriptedExecutor;

const CANVAS_SHELL_ORIGIN: &str = "thintalk-asset://shell";

/// Sends a browser-style preflight for a POST from `origin` with an optional `Host`.
async fn preflight_with_host(host: Option<&str>, origin: &str) -> Response<Body> {
    let application = astronomical_daemon::build_application(ScriptedExecutor::ready(Vec::new()));
    let mut request_builder = Request::builder()
        .method(Method::OPTIONS)
        .uri("/v1/models")
        .header(header::ORIGIN, origin)
        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
        .header(header::ACCESS_CONTROL_REQUEST_HEADERS, "content-type");
    if let Some(host_value) = host {
        request_builder = request_builder.header(header::HOST, host_value);
    }
    application
        .oneshot(
            request_builder
                .body(Body::empty())
                .expect("the preflight request should be valid"),
        )
        .await
        .expect("the application should answer the preflight")
}

fn allowed_origin_of(response: &Response<Body>) -> Option<String> {
    response
        .headers()
        .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
        .and_then(header_text)
}

fn header_text(header_value: &header::HeaderValue) -> Option<String> {
    header_value.to_str().ok().map(str::to_owned)
}

#[tokio::test]
async fn should_allow_the_thin_talk_canvas_origin_with_its_methods_and_http_preflight_max_age() {
    let response = preflight_with_host(Some("127.0.0.1:6733"), CANVAS_SHELL_ORIGIN).await;

    assert_eq!(
        allowed_origin_of(&response).as_deref(),
        Some(CANVAS_SHELL_ORIGIN)
    );
    let allowed_methods = response
        .headers()
        .get(header::ACCESS_CONTROL_ALLOW_METHODS)
        .and_then(header_text)
        .expect("an allowed preflight should list its methods");
    for expected_method in ["GET", "POST", "OPTIONS"] {
        assert!(
            allowed_methods.contains(expected_method),
            "{expected_method} missing from {allowed_methods}"
        );
    }
    for disallowed_method in ["PUT", "DELETE"] {
        assert!(
            !allowed_methods.contains(disallowed_method),
            "{disallowed_method} must not be allowed in {allowed_methods}"
        );
    }
    assert_eq!(
        response
            .headers()
            .get(header::ACCESS_CONTROL_MAX_AGE)
            .and_then(header_text)
            .as_deref(),
        Some("3600")
    );
}

#[tokio::test]
async fn should_allow_only_exact_same_instance_loopback_origins() {
    for (host, loopback_origin) in [
        ("127.0.0.1:6733", "http://127.0.0.1:6733"),
        ("localhost:6733", "http://localhost:6733"),
        ("[::1]:6733", "http://[::1]:6733"),
    ] {
        let response = preflight_with_host(Some(host), loopback_origin).await;

        assert_eq!(
            allowed_origin_of(&response).as_deref(),
            Some(loopback_origin),
            "{loopback_origin} matching {host} should be allowed"
        );
    }
}

#[tokio::test]
async fn should_not_allow_cross_port_or_cross_host_loopback_origins() {
    for (host, loopback_origin) in [
        (Some("127.0.0.1:6733"), "http://127.0.0.1:5173"),
        (Some("127.0.0.1:6733"), "http://localhost:3000"),
        (Some("127.0.0.1:6733"), "http://localhost:6733"),
        (None, "http://127.0.0.1:5173"),
    ] {
        let response = preflight_with_host(host, loopback_origin).await;

        assert_eq!(
            allowed_origin_of(&response),
            None,
            "{loopback_origin} with host {host:?} must not be allowed"
        );
    }
}

#[tokio::test]
async fn should_reject_preflight_with_rebound_host_before_answering_cors() {
    let response = preflight_with_host(Some("attacker.example:6733"), CANVAS_SHELL_ORIGIN).await;

    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert_eq!(allowed_origin_of(&response), None);
    let body_bytes = to_bytes(response.into_body(), 4 * 1024)
        .await
        .expect("the refusal body should be readable");
    let refusal_json: serde_json::Value =
        serde_json::from_slice(&body_bytes).expect("the refusal body should be JSON");
    assert_eq!(refusal_json["status"], "forbidden_host");
}

#[tokio::test]
async fn should_not_allow_a_foreign_origin() {
    let response = preflight_with_host(Some("127.0.0.1:6733"), "https://example.com").await;

    assert_eq!(allowed_origin_of(&response), None);
}

/// A loopback prefix match without the port separator would admit any host
/// that merely starts with "localhost" or "127.0.0.1".
#[tokio::test]
async fn should_not_allow_a_lookalike_of_a_loopback_host() {
    for lookalike_origin in [
        "http://localhost.evil.example",
        "http://127.0.0.1.evil.example",
        "https://localhost:6733",
    ] {
        let response = preflight_with_host(Some("127.0.0.1:6733"), lookalike_origin).await;

        assert_eq!(
            allowed_origin_of(&response),
            None,
            "{lookalike_origin} must not be allowed"
        );
    }
}
