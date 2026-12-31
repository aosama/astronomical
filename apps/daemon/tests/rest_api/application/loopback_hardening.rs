//! Route-level checks for issue #3320: every control route rejects foreign,
//! cross-port, opaque, Thin Talk (where strict), and rebound requests, while
//! every inference, read, and console route rejects non-loopback `Host` headers.

use astronomical_daemon::{ShutdownController, build_application, build_application_with_shutdown};
use axum::{
    body::{Body, to_bytes},
    http::{Request, Response, StatusCode, header},
};
use std::time::Duration;
use tower::ServiceExt;

use crate::rest_api::stand_in_worker::{launch_stand_in_worker_application, run_bounded_test};
use crate::support::ScriptedExecutor;

const STRICT_CONTROL_ROUTES: [(&str, &str); 15] = [
    ("POST", "/v1/config/reveal"),
    ("POST", "/v1/config/reload"),
    ("GET", "/v1/config"),
    ("PUT", "/v1/config"),
    ("POST", "/v1/config/reset"),
    ("PUT", "/v1/config/menu-bar"),
    ("PUT", "/v1/config/neural-engine-prefill"),
    ("PUT", "/v1/config/maximum-mlx-memory"),
    ("DELETE", "/v1/ssd-prompt-cache"),
    ("POST", "/v1/control/unload-model"),
    ("POST", "/v1/control/shutdown"),
    ("POST", "/v1/control/external-api"),
    ("POST", "/v1/requests/active/cancel"),
    ("POST", "/v1/library/reveal"),
    ("POST", "/v1/library/remove"),
];

const REJECTED_CONTROL_HEADER_CASES: [(&str, &[(&str, &str)]); 11] = [
    (
        "foreign origin",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "https://evil.example"),
        ],
    ),
    (
        "cross-port 127.0.0.1 origin",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "http://127.0.0.1:5173"),
        ],
    ),
    (
        "cross-port localhost origin",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "http://localhost:3000"),
        ],
    ),
    (
        "cross-host loopback origin",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "http://localhost:6733"),
        ],
    ),
    (
        "thin talk origin on strict route",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "thintalk-asset://shell"),
        ],
    ),
    (
        "opaque null origin",
        &[("host", "127.0.0.1:6733"), ("origin", "null")],
    ),
    (
        "rebound host with matching origin",
        &[
            ("host", "attacker.example:6733"),
            ("origin", "http://attacker.example:6733"),
        ],
    ),
    (
        "rebound host without origin",
        &[("host", "attacker.example:6733")],
    ),
    (
        "cross-site fetch metadata without origin",
        &[("host", "127.0.0.1:6733"), ("sec-fetch-site", "cross-site")],
    ),
    (
        "same-site fetch metadata without origin",
        &[("host", "localhost:6733"), ("sec-fetch-site", "same-site")],
    ),
    (
        "duplicate host headers",
        &[
            ("host", "127.0.0.1:6733"),
            ("host", "attacker.example:6733"),
        ],
    ),
];

async fn send_request(
    application: &axum::Router,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
) -> Response<Body> {
    let mut request_builder = Request::builder().method(method).uri(path);
    for (header_name, header_value) in headers {
        request_builder = request_builder.header(*header_name, *header_value);
    }
    let request_body = if matches!(method, "POST" | "PUT") {
        request_builder = request_builder.header(header::CONTENT_TYPE, "application/json");
        Body::from("{}")
    } else {
        Body::empty()
    };
    application
        .clone()
        .oneshot(
            request_builder
                .body(request_body)
                .expect("the request should be valid"),
        )
        .await
        .expect("the application should respond")
}

async fn response_json(response: Response<Body>) -> serde_json::Value {
    let body_bytes = to_bytes(response.into_body(), 16 * 1024)
        .await
        .expect("the response body should be readable");
    serde_json::from_slice(&body_bytes).expect("the response body should be JSON")
}

#[tokio::test]
async fn should_refuse_foreign_cross_port_thin_talk_and_rebound_requests_on_every_control_route() {
    run_bounded_test(async {
        let test_context = launch_stand_in_worker_application().await;
        for (method, path) in STRICT_CONTROL_ROUTES {
            for (case_label, headers) in REJECTED_CONTROL_HEADER_CASES {
                let response = send_request(&test_context.application, method, path, headers).await;
                assert_eq!(
                    response.status(),
                    StatusCode::FORBIDDEN,
                    "{method} {path} must reject {case_label}"
                );
            }
        }
        test_context.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn should_allow_same_instance_observatory_and_non_browser_clients_on_control_routes() {
    run_bounded_test(async {
        let test_context = launch_stand_in_worker_application().await;
        let observatory_headers = [
            ("host", "127.0.0.1:6733"),
            ("origin", "http://127.0.0.1:6733"),
            ("sec-fetch-site", "same-origin"),
        ];
        let tool_headers = [("host", "127.0.0.1:6733")];

        for headers in [&observatory_headers[..], &tool_headers[..]] {
            assert_eq!(
                send_request(&test_context.application, "GET", "/v1/config", headers)
                    .await
                    .status(),
                StatusCode::OK
            );
            assert_eq!(
                send_request(
                    &test_context.application,
                    "DELETE",
                    "/v1/ssd-prompt-cache",
                    headers
                )
                .await
                .status(),
                StatusCode::OK
            );
            assert_ne!(
                send_request(
                    &test_context.application,
                    "POST",
                    "/v1/control/unload-model",
                    headers
                )
                .await
                .status(),
                StatusCode::FORBIDDEN
            );
        }
        test_context.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn should_guard_shutdown_and_config_reveal_without_spawning_finder() {
    let shutdown_controller = ShutdownController::new();
    let mut shutdown_receiver = shutdown_controller.subscribe();
    let shutdown_app =
        build_application_with_shutdown(ScriptedExecutor::ready(Vec::new()), shutdown_controller);

    let rejected_shutdown = send_request(
        &shutdown_app,
        "POST",
        "/v1/control/shutdown",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "http://localhost:3000"),
        ],
    )
    .await;
    assert_eq!(rejected_shutdown.status(), StatusCode::FORBIDDEN);
    assert!(!*shutdown_receiver.borrow());

    let accepted_shutdown = send_request(
        &shutdown_app,
        "POST",
        "/v1/control/shutdown",
        &[("host", "127.0.0.1:6733")],
    )
    .await;
    assert_eq!(accepted_shutdown.status(), StatusCode::ACCEPTED);
    tokio::time::timeout(Duration::from_secs(2), shutdown_receiver.changed())
        .await
        .expect("shutdown signal should arrive")
        .expect("shutdown watch should stay open");
    assert!(*shutdown_receiver.borrow());

    // Without a config resolver, clearing the guard returns 404 instead of launching Finder.
    let no_resolver_app = build_application(ScriptedExecutor::ready(Vec::new()));
    let rejected_reveal = send_request(
        &no_resolver_app,
        "POST",
        "/v1/config/reveal",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "https://evil.example"),
        ],
    )
    .await;
    assert_eq!(rejected_reveal.status(), StatusCode::FORBIDDEN);
    let allowed_reveal = send_request(
        &no_resolver_app,
        "POST",
        "/v1/config/reveal",
        &[
            ("host", "127.0.0.1:6733"),
            ("origin", "http://127.0.0.1:6733"),
        ],
    )
    .await;
    assert_eq!(allowed_reveal.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn should_reject_non_loopback_host_headers_on_every_inference_read_and_console_route() {
    let application = build_application(ScriptedExecutor::ready(Vec::new()));
    let routes = [
        ("GET", "/"),
        ("GET", "/health"),
        ("GET", "/ready"),
        ("GET", "/v1/status"),
        ("GET", "/v1/models"),
        ("GET", "/v1/skill"),
        ("GET", "/v1/ssd-prompt-cache/stats"),
        ("GET", "/v1/experts/stats"),
        ("GET", "/v1/library/catalog"),
        ("GET", "/v1/library/updates"),
        ("GET", "/v1/system/telemetry"),
        ("GET", "/v1/clients/activity"),
        ("GET", "/v1/problem-reports"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/v1/images/generations"),
        ("POST", "/v1/embeddings"),
        ("POST", "/v1/systemone"),
        ("POST", "/v1/audio/speech"),
        ("POST", "/v1/audio/transcriptions"),
    ];
    let bad_host_cases: [&[(&str, &str)]; 4] = [
        &[("host", "attacker.example:6733")],
        &[("host", "localhost.attacker.example:6733")],
        &[("host", "0.0.0.0:6733")],
        &[
            ("host", "127.0.0.1:6733"),
            ("host", "attacker.example:6733"),
        ],
    ];

    for (method, path) in routes {
        for bad_headers in bad_host_cases {
            let response = send_request(&application, method, path, bad_headers).await;
            assert_eq!(
                response.status(),
                StatusCode::FORBIDDEN,
                "{method} {path} must reject {bad_headers:?}"
            );
            assert_eq!(
                response_json(response).await["status"],
                "forbidden_host",
                "{method} {path} must report forbidden_host"
            );
        }
    }
}

#[tokio::test]
async fn should_allow_loopback_hosts_and_thin_talk_on_read_and_admitted_routes() {
    let application = build_application(ScriptedExecutor::ready(Vec::new()));
    for loopback_host in [
        "127.0.0.1:6733",
        "localhost:6733",
        "Localhost:6733",
        "[::1]:6733",
    ] {
        for path in ["/", "/health", "/v1/status", "/v1/models"] {
            let response =
                send_request(&application, "GET", path, &[("host", loopback_host)]).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{path} should answer {loopback_host}"
            );
        }
    }

    let thin_talk_headers = [
        ("host", "127.0.0.1:6733"),
        ("origin", "thintalk-asset://shell"),
        ("sec-fetch-site", "cross-site"),
    ];
    for path in [
        "/v1/status",
        "/v1/models",
        "/v1/library/updates",
        "/v1/problem-reports",
    ] {
        let response = send_request(&application, "GET", path, &thin_talk_headers).await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{path} should still answer Thin Talk on loopback"
        );
    }
}
