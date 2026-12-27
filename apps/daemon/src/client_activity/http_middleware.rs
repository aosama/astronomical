//! Axum middleware that attributes local loopback inference requests to their
//! OS-verified peer process, enforces the external-API pause switch, and keeps
//! the live activity entry open across the full streaming response body (#3319).

use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::{
    Json,
    body::{Body, BodyDataStream, HttpBody},
    extract::{ConnectInfo, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::Stream;
use rest_contract::OpenAiErrorResponse;

use super::activity_monitor::ActiveClientRequestGuard;
use super::peer_attribution::{ClientIdentity, PeerTransport, resolve_loopback_peer_async};
use crate::application::ApplicationState;
use crate::rest::loopback_browser_guard::THIN_TALK_CANVAS_ORIGIN;

/// Attaches client attribution and external-API pause enforcement to an
/// inference endpoint. Wraps the returned response body so SSE streams keep
/// the active-request entry alive until completion or client disconnect.
pub(crate) async fn track_inference_client_activity(
    State(application_state): State<ApplicationState>,
    request: Request,
    next: Next,
) -> Response {
    let endpoint = request.uri().path().to_owned();
    let headers = request.headers();
    let user_agent = extract_user_agent(headers);
    let is_native_chat_origin = is_native_thin_talk_request(headers);
    let peer_address = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connect_info| connect_info.0);
    let local_port = extract_host_port(headers);
    let verified_process = resolve_loopback_peer_async(peer_address, local_port).await;
    let identity = ClientIdentity {
        verified: verified_process,
        user_agent,
        transport: PeerTransport::HttpLoopback,
    };

    if application_state
        .client_activity_monitor
        .is_external_api_paused()
        && !is_native_chat_origin
    {
        application_state
            .client_activity_monitor
            .record_rejected_request(
                identity,
                endpoint,
                None,
                StatusCode::SERVICE_UNAVAILABLE.as_u16(),
            );
        return external_api_paused_response();
    }

    let worker_snapshot = application_state
        .generation_executor
        .worker_health_snapshot();
    let mut active_guard = application_state.client_activity_monitor.begin_request(
        identity,
        endpoint,
        None,
        &worker_snapshot,
    );
    active_guard.set_worker_snapshot_provider(Arc::clone(&application_state.generation_executor));

    let response = next.run(request).await;
    active_guard.set_http_status(response.status().as_u16());
    attach_guard_to_response_body(response, active_guard)
}

fn attach_guard_to_response_body(
    response: Response,
    active_guard: ActiveClientRequestGuard,
) -> Response {
    let (mut parts, body) = response.into_parts();
    // Wrapping a fixed-length body in `Body::from_stream` erases its exact
    // `size_hint`, which would cause Hyper to switch non-streaming JSON
    // responses from `Content-Length` to `Transfer-Encoding: chunked`.
    // Preserve the exact length in `Content-Length` when known so HTTP/1.1
    // framing stays identical to an unwrapped response while SSE streams
    // (`exact() == None`) continue streaming with the guard held open.
    if let Some(exact_content_length) = body.size_hint().exact()
        && !parts.headers.contains_key(header::CONTENT_LENGTH)
        && !parts.headers.contains_key(header::TRANSFER_ENCODING)
    {
        parts.headers.insert(
            header::CONTENT_LENGTH,
            HeaderValue::from(exact_content_length),
        );
    }
    let guarded_stream = GuardedBodyStream {
        inner: body.into_data_stream(),
        _guard: active_guard,
    };
    Response::from_parts(parts, Body::from_stream(guarded_stream))
}

struct GuardedBodyStream {
    inner: BodyDataStream,
    _guard: ActiveClientRequestGuard,
}

impl Stream for GuardedBodyStream {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // SAFETY: `GuardedBodyStream` is structurally pinned on `inner`; `_guard`
        // is `Unpin` and never moved out via `Pin`.
        let this = self.get_mut();
        Pin::new(&mut this.inner).poll_next(cx)
    }
}

fn extract_user_agent(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::USER_AGENT)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn is_native_thin_talk_request(headers: &HeaderMap) -> bool {
    headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|origin| origin == THIN_TALK_CANVAS_ORIGIN)
}

fn extract_host_port(headers: &HeaderMap) -> Option<u16> {
    let host = headers.get(header::HOST)?.to_str().ok()?;
    let (_, port_text) = host.rsplit_once(':')?;
    if port_text.ends_with(']') {
        return None;
    }
    port_text.parse::<u16>().ok()
}

fn external_api_paused_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(OpenAiErrorResponse::service_unavailable(
            "External API requests are paused in Astronomical Observatory.",
            Some("external_api_paused"),
        )),
    )
        .into_response()
}
