//! End-to-end REST API integration tests for live local client visibility,
//! metadata-only history, cancellation, and external-API pause control (#3319).

use std::net::SocketAddr;

use astronomical_daemon::{ChatGenerationStreamEvent, build_application};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use ipc_protocol::ChatGenerationCompletionReason;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

use crate::rest_api::http_exchange_fixtures::{
    get_response, post_json_request, read_json_body, read_text_body,
};
use crate::support::{MODEL_ID, ScriptedExecutor};

const SENSITIVE_PROMPT_SENTINEL: &str = "PRIVATE_USER_PROMPT_TOKEN_DO_NOT_LOG";
const SENSITIVE_REPLY_SENTINEL: &str = "PRIVATE_MODEL_REPLY_TOKEN_DO_NOT_LOG";

fn chat_completion_payload() -> serde_json::Value {
    json!({
        "model": MODEL_ID,
        "messages": [
            { "role": "user", "content": SENSITIVE_PROMPT_SENTINEL }
        ]
    })
}

fn ready_chat_executor() -> ScriptedExecutor {
    ScriptedExecutor::ready(vec![
        ChatGenerationStreamEvent::TextFragment(SENSITIVE_REPLY_SENTINEL.to_owned()),
        ChatGenerationStreamEvent::Completed {
            prompt_token_count: 14,
            generated_token_count: 9,
            reasoning_token_count: 0,
            astro_ssd_prompt_cache_restored_token_count: 0,
            reason: ChatGenerationCompletionReason::EndOfSequence,
        },
    ])
}

#[tokio::test]
async fn should_serve_the_clients_observatory_route_and_assets() {
    let application = build_application(ScriptedExecutor::ready(Vec::new()));

    let shell_response = get_response(&application, "/clients").await;
    assert_eq!(shell_response.status(), StatusCode::OK);
    let shell_text = read_text_body(shell_response, 1024 * 1024).await;
    for expected_marker in [
        "data-observatory-destination=\"clients\"",
        "data-observatory-view=\"clients\"",
        "id=\"clients-pause-external-api\"",
        "id=\"clients-stop-active-request\"",
        "id=\"overview-now-client\"",
        "src=\"/clients.js\"",
        "href=\"/clients.css\"",
    ] {
        assert!(
            shell_text.contains(expected_marker),
            "Observatory shell should include {expected_marker}"
        );
    }

    let script_response = get_response(&application, "/clients.js").await;
    assert_eq!(script_response.status(), StatusCode::OK);
    let script_text = read_text_body(script_response, 256 * 1024).await;
    assert!(script_text.contains("/v1/clients/activity"));
    assert!(script_text.contains("/v1/control/external-api"));
    assert!(script_text.contains("/v1/requests/active/cancel"));

    let stylesheet_response = get_response(&application, "/clients.css").await;
    assert_eq!(stylesheet_response.status(), StatusCode::OK);
    let stylesheet_text = read_text_body(stylesheet_response, 256 * 1024).await;
    assert!(stylesheet_text.contains(".clients-history-table"));
}

#[tokio::test]
async fn should_track_in_flight_client_on_status_and_record_metadata_only_history_on_completion() {
    let application = build_application(ready_chat_executor());

    let idle_activity = read_json_body(
        get_response(&application, "/v1/clients/activity").await,
        64 * 1024,
    )
    .await;
    assert_eq!(idle_activity["external_api_paused"], json!(false));
    assert_eq!(idle_activity["active_client"], json!(null));
    assert_eq!(idle_activity["active_requests"], json!([]));
    assert_eq!(idle_activity["recent_requests"], json!([]));

    let chat_request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::USER_AGENT, "IntegrationProbe/2.0")
        .body(Body::from(chat_completion_payload().to_string()))
        .expect("the chat request should be valid");
    let chat_response = application
        .clone()
        .oneshot(chat_request)
        .await
        .expect("the chat request should succeed");
    assert_eq!(chat_response.status(), StatusCode::OK);

    // While the response body stream has not yet drained, the RAII request
    // guard stays alive so `/v1/status` and `/v1/clients/activity` surface it.
    let active_status =
        read_json_body(get_response(&application, "/v1/status").await, 64 * 1024).await;
    assert_eq!(
        active_status["active_client"]["endpoint"],
        json!("/v1/chat/completions")
    );
    assert_eq!(
        active_status["active_client"]["user_agent"],
        json!("IntegrationProbe/2.0")
    );
    assert_eq!(
        active_status["active_client"]["transport"],
        json!("http_loopback")
    );

    // Consuming the response body finishes the stream and records the entry
    // in the metadata-only recent history ring buffer.
    let _chat_body = to_bytes(chat_response.into_body(), 1024 * 1024)
        .await
        .expect("the chat response body should be readable");

    let completed_activity = read_json_body(
        get_response(&application, "/v1/clients/activity").await,
        64 * 1024,
    )
    .await;
    assert_eq!(completed_activity["active_client"], json!(null));
    let recent_requests = completed_activity["recent_requests"]
        .as_array()
        .expect("recent_requests should be an array");
    assert_eq!(recent_requests.len(), 1);
    assert_eq!(
        recent_requests[0]["endpoint"],
        json!("/v1/chat/completions")
    );
    assert_eq!(
        recent_requests[0]["user_agent"],
        json!("IntegrationProbe/2.0")
    );
    assert_eq!(recent_requests[0]["status"], json!("completed"));
    assert_eq!(recent_requests[0]["http_status"], json!(200));

    let serialized_activity = completed_activity.to_string();
    assert!(
        !serialized_activity.contains(SENSITIVE_PROMPT_SENTINEL),
        "client activity feed must never store prompt text"
    );
    assert!(
        !serialized_activity.contains(SENSITIVE_REPLY_SENTINEL),
        "client activity feed must never store model reply text"
    );
}

async fn set_external_api_paused(application: &axum::Router, paused: bool) {
    let response = application
        .clone()
        .oneshot(post_json_request(
            "/v1/control/external-api",
            json!({ "paused": paused }),
        ))
        .await
        .expect("external-api control should respond");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        read_json_body(response, 16 * 1024).await["external_api_paused"],
        json!(paused)
    );
}

async fn send_chat_with_header(
    application: &axum::Router,
    header_name: header::HeaderName,
    header_value: &str,
) -> axum::response::Response {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header_name, header_value)
        .body(Body::from(chat_completion_payload().to_string()))
        .expect("chat request should be valid");
    application
        .clone()
        .oneshot(request)
        .await
        .expect("chat request should return a response")
}

#[tokio::test]
async fn should_pause_external_inference_while_keeping_observatory_and_native_chat_usable() {
    let application = build_application(ready_chat_executor());
    set_external_api_paused(&application, true).await;

    let paused_status =
        read_json_body(get_response(&application, "/v1/status").await, 64 * 1024).await;
    assert_eq!(paused_status["external_api_paused"], json!(true));

    // External API inference callers receive 503 with `external_api_paused`.
    let rejected_response =
        send_chat_with_header(&application, header::USER_AGENT, "ExternalAgent/1.0").await;
    assert_eq!(rejected_response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let error_document = read_json_body(rejected_response, 16 * 1024).await;
    assert_eq!(
        error_document["error"]["code"],
        json!("external_api_paused")
    );

    // Native Thin Talk Chat remains usable even while external API is paused.
    let native_response =
        send_chat_with_header(&application, header::ORIGIN, "thintalk-asset://shell").await;
    assert_eq!(native_response.status(), StatusCode::OK);
    let _native_body = to_bytes(native_response.into_body(), 1024 * 1024)
        .await
        .expect("native chat body should drain");

    let activity = read_json_body(
        get_response(&application, "/v1/clients/activity").await,
        64 * 1024,
    )
    .await;
    let recent_requests = activity["recent_requests"]
        .as_array()
        .expect("recent_requests should be an array");
    assert_eq!(recent_requests.len(), 2);
    assert_eq!(recent_requests[0]["status"], json!("completed"));
    assert_eq!(recent_requests[1]["status"], json!("rejected"));
    assert_eq!(recent_requests[1]["http_status"], json!(503));
    assert_eq!(recent_requests[1]["user_agent"], json!("ExternalAgent/1.0"));

    // Resuming restores external API inference immediately.
    set_external_api_paused(&application, false).await;
    let resumed_chat = application
        .clone()
        .oneshot(post_json_request(
            "/v1/chat/completions",
            chat_completion_payload(),
        ))
        .await
        .expect("resumed request should succeed");
    assert_eq!(resumed_chat.status(), StatusCode::OK);
}

#[tokio::test]
async fn should_cancel_active_request_and_report_idle_when_none_running() {
    let application = build_application(ready_chat_executor());

    let idle_cancel = application
        .clone()
        .oneshot(post_json_request("/v1/requests/active/cancel", json!({})))
        .await
        .expect("cancel while idle should respond");
    assert_eq!(idle_cancel.status(), StatusCode::OK);
    let idle_cancel_json = read_json_body(idle_cancel, 16 * 1024).await;
    assert_eq!(idle_cancel_json["status"], json!("idle"));
    assert_eq!(idle_cancel_json["cancelled"], json!(false));

    let in_flight_response = application
        .clone()
        .oneshot(post_json_request(
            "/v1/chat/completions",
            chat_completion_payload(),
        ))
        .await
        .expect("chat request should start");
    assert_eq!(in_flight_response.status(), StatusCode::OK);

    let active_cancel = application
        .clone()
        .oneshot(post_json_request("/v1/requests/active/cancel", json!({})))
        .await
        .expect("cancel while active should respond");
    assert_eq!(active_cancel.status(), StatusCode::OK);
    let active_cancel_json = read_json_body(active_cancel, 16 * 1024).await;
    assert_eq!(active_cancel_json["status"], json!("cancelled"));
    assert_eq!(active_cancel_json["cancelled"], json!(true));

    drop(in_flight_response);

    let activity = read_json_body(
        get_response(&application, "/v1/clients/activity").await,
        64 * 1024,
    )
    .await;
    assert_eq!(activity["recent_requests"][0]["status"], json!("cancelled"));
}

async fn send_raw_loopback_chat_request(bound_address: SocketAddr, user_agent: &str) -> String {
    let request_body = chat_completion_payload().to_string();
    let raw_http_request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nUser-Agent: {user_agent}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        bound_address.port(),
        request_body.len(),
        request_body
    );
    let mut client_stream = tokio::net::TcpStream::connect(bound_address)
        .await
        .expect("loopback TCP client should connect");
    client_stream
        .write_all(raw_http_request.as_bytes())
        .await
        .expect("raw HTTP request should write");
    let mut raw_response = Vec::new();
    client_stream
        .read_to_end(&mut raw_response)
        .await
        .expect("HTTP response should finish");
    String::from_utf8_lossy(&raw_response).into_owned()
}

#[tokio::test]
async fn should_resolve_os_verified_loopback_peer_process_separately_from_spoofed_user_agent() {
    let application = build_application(ready_chat_executor());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback listener should bind");
    let bound_address = listener
        .local_addr()
        .expect("bound listener address should be available");
    let server_router = application.clone();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            server_router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let response_text =
        send_raw_loopback_chat_request(bound_address, "Spoofed-First-Party-App/9.9").await;
    assert!(
        response_text.starts_with("HTTP/1.1 200"),
        "expected HTTP 200 over live loopback TCP, got: {response_text}"
    );
    let lowercase_response_headers = response_text
        .split("\r\n\r\n")
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    assert!(
        lowercase_response_headers.contains("content-length:")
            && !lowercase_response_headers.contains("transfer-encoding: chunked"),
        "non-streaming JSON response must preserve Content-Length framing, got headers:\n{lowercase_response_headers}"
    );

    let activity = read_json_body(
        get_response(&application, "/v1/clients/activity").await,
        64 * 1024,
    )
    .await;
    server_handle.abort();

    let recent_requests = activity["recent_requests"]
        .as_array()
        .expect("recent_requests should be an array");
    assert_eq!(recent_requests.len(), 1);
    let record = &recent_requests[0];
    assert_eq!(
        record["user_agent"],
        json!("Spoofed-First-Party-App/9.9"),
        "self-reported User-Agent must be preserved in its own untrusted field"
    );
    assert_eq!(record["transport"], json!("http_loopback"));

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let verified_process = &record["verified_process"];
        assert_eq!(
            verified_process["pid"],
            json!(std::process::id()),
            "OS-verified loopback peer PID must match this test process rather than the spoofed User-Agent"
        );
        assert!(
            verified_process["executable_name"]
                .as_str()
                .is_some_and(|name| !name.is_empty()),
            "verified executable_name should be populated"
        );
    }
}
