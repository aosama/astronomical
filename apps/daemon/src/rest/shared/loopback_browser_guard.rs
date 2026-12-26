//! Enforces a two-layer loopback boundary against cross-site requests and DNS rebinding.
//!
//! Binding to loopback keeps other machines out, but a web page on this Mac can
//! still reach the daemon if a hostile domain resolves here (DNS rebinding) or
//! if another local origin makes requests to this port. Layer one runs
//! `refuse_non_loopback_host` on every route, including CORS preflights, so no
//! rebound or malformed `Host` header is answered. Layer two attaches origin and
//! `Sec-Fetch-Site` guards to control-plane routers that act on this Mac
//! (reading or rewriting `config.json`, reloading or shutting down, clearing
//! caches, starting downloads, revealing folders, moving models to the Trash),
//! and CORS no longer admits arbitrary loopback ports. Non-browser tools send
//! no `Origin` or `Sec-Fetch-Site` and name a loopback `Host`, so they pass.

use axum::{
    Json, Router,
    http::{HeaderMap, HeaderValue, StatusCode, header, request::Parts},
    response::{IntoResponse, Response},
};

const SEC_FETCH_SITE_HEADER: header::HeaderName = header::HeaderName::from_static("sec-fetch-site");

fn is_port_number(port_text: &str) -> bool {
    // Reject non-digits explicitly because `u16::from_str` accepts a leading `+`.
    if port_text.is_empty()
        || !port_text
            .bytes()
            .all(|port_byte| port_byte.is_ascii_digit())
    {
        return false;
    }
    port_text
        .parse::<u16>()
        .is_ok_and(|port_number| port_number > 0)
}

fn names_loopback(host: &str) -> bool {
    let (host_name, port_text) = match host.rsplit_once(':') {
        // An IPv6 literal's own colons sit inside its brackets.
        Some((host_name, port_text)) if !port_text.ends_with(']') => (host_name, Some(port_text)),
        _ => (host, None),
    };
    let is_valid_port = match port_text {
        Some(port_text) => is_port_number(port_text),
        None => true,
    };
    let is_loopback_name = host_name == "127.0.0.1"
        || host_name == "[::1]"
        || host_name.eq_ignore_ascii_case("localhost");
    is_valid_port && is_loopback_name
}

/// `Origin` must be exactly this instance's own page, not merely some loopback
/// origin, because another local web server is a different site.
fn request_comes_from_this_instance(host: Option<&str>, origin: Option<&str>) -> bool {
    match (host, origin) {
        (None, None) => true,
        (None, Some(_)) => false,
        (Some(host), None) => names_loopback(host),
        (Some(host), Some(origin)) => {
            names_loopback(host)
                && origin
                    .strip_prefix("http://")
                    .is_some_and(|origin_host| origin_host.eq_ignore_ascii_case(host))
        }
    }
}

/// Rejects `cross-site` and `same-site` (which browsers send across distinct
/// loopback ports even when `Origin` is omitted on simple requests).
fn is_allowed_fetch_site(sec_fetch_site: Option<&str>) -> bool {
    match sec_fetch_site {
        None => true,
        Some(fetch_site) => {
            fetch_site.eq_ignore_ascii_case("same-origin")
                || fetch_site.eq_ignore_ascii_case("none")
        }
    }
}

/// `None` when the header is non-text or repeated, refusing header smuggling.
fn header_text(headers: &HeaderMap, header_name: header::HeaderName) -> Option<Option<&str>> {
    let mut header_values = headers.get_all(header_name).iter();
    let Some(first_header_value) = header_values.next() else {
        return Some(None);
    };
    if header_values.next().is_some() {
        return None;
    }
    first_header_value.to_str().ok().map(Some)
}

/// The Thin Talk canvas's page origin. It is a custom URL scheme that only the
/// Mac app's own web view serves, and browsers set `Origin` themselves, so no
/// web page can claim it; the download, update, and problem-report routes
/// accept it because Astro drives those flows from that canvas.
pub(crate) const THIN_TALK_CANVAS_ORIGIN: &str = "thintalk-asset://shell";

fn forbidden_response(status: &'static str, message: &'static str) -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({
            "status": status,
            "message": message,
        })),
    )
        .into_response()
}

async fn run_unless_refused(
    request: axum::extract::Request,
    next: axum::middleware::Next,
    refusal: Option<Response>,
) -> Response {
    match refusal {
        Some(refusal) => refusal,
        None => next.run(request).await,
    }
}

/// Global DNS-rebinding check applied before routing and CORS preflight handling.
/// Missing `Host` is allowed only to preserve in-process `oneshot` unit tests;
/// HTTP/1.1 connections over TCP require `Host` at the hyper layer.
pub(crate) fn refusal_for_non_loopback_host(headers: &HeaderMap) -> Option<Response> {
    match header_text(headers, header::HOST) {
        Some(None) => None,
        Some(Some(host)) if names_loopback(host) => None,
        _ => Some(forbidden_response(
            "forbidden_host",
            "this server only answers loopback Host headers",
        )),
    }
}

/// Outer middleware that refuses any request carrying a non-loopback, invalid,
/// or repeated `Host` header across every route, including CORS preflights.
pub(crate) async fn refuse_non_loopback_host(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let refusal = refusal_for_non_loopback_host(request.headers());
    run_unless_refused(request, next, refusal).await
}

/// Admits only the Thin Talk canvas (with a loopback or absent `Host`) or the
/// exact same-instance loopback origin matching the request's `Host` header.
pub(crate) fn is_allowed_canvas_cors_origin(origin: &HeaderValue, request_parts: &Parts) -> bool {
    let Ok(origin_text) = origin.to_str() else {
        return false;
    };
    let Some(host) = header_text(&request_parts.headers, header::HOST) else {
        return false;
    };
    if origin_text == THIN_TALK_CANVAS_ORIGIN {
        return host.is_none_or(names_loopback);
    }
    match host {
        Some(host) => request_comes_from_this_instance(Some(host), Some(origin_text)),
        None => false,
    }
}

/// The refusal to answer with, or `None` when the request may proceed.
pub(crate) fn refusal_for_foreign_request(headers: &HeaderMap) -> Option<Response> {
    refusal_unless_from(headers, &[])
}

/// As `refusal_for_foreign_request`, but also admitting the named app origins,
/// still only with a loopback `Host`, so a rebound domain stays refused.
fn refusal_unless_from(headers: &HeaderMap, admitted_app_origins: &[&str]) -> Option<Response> {
    let is_allowed = match (
        header_text(headers, header::HOST),
        header_text(headers, header::ORIGIN),
        header_text(headers, SEC_FETCH_SITE_HEADER),
    ) {
        (Some(host), Some(origin), Some(sec_fetch_site)) => {
            is_admitted_app_request(host, origin, admitted_app_origins)
                || (request_comes_from_this_instance(host, origin)
                    && is_allowed_fetch_site(sec_fetch_site))
        }
        _ => false,
    };
    if is_allowed {
        return None;
    }
    Some(forbidden_response(
        "forbidden_origin",
        "this endpoint only answers this instance's own Observatory page",
    ))
}

fn is_admitted_app_request(
    host: Option<&str>,
    origin: Option<&str>,
    admitted_app_origins: &[&str],
) -> bool {
    match (host, origin) {
        (Some(host), Some(origin)) => {
            names_loopback(host) && admitted_app_origins.contains(&origin)
        }
        _ => false,
    }
}

/// The same refusal as a route layer, for routers whose every endpoint acts on
/// this Mac (Finder reveals, moving models to the Trash), so a new handler on
/// such a router cannot forget the check.
pub(crate) async fn refuse_foreign_browser_requests(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let refusal = refusal_for_foreign_request(request.headers());
    run_unless_refused(request, next, refusal).await
}

/// Wraps a router so every route on it refuses foreign, cross-port, opaque,
/// and cross-site browser requests while keeping non-browser loopback tools.
pub(crate) fn guard_local_control_router<S>(router: Router<S>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router.route_layer(axum::middleware::from_fn(refuse_foreign_browser_requests))
}

/// The route layer for the download controls: this instance's own page and
/// the Thin Talk canvas, whose Astro reads status and starts downloads.
pub(crate) async fn refuse_foreign_browser_requests_except_thin_talk(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let refusal = refusal_unless_from(request.headers(), &[THIN_TALK_CANVAS_ORIGIN]);
    run_unless_refused(request, next, refusal).await
}

#[cfg(test)]
#[path = "loopback_browser_guard_tests.rs"]
mod tests;
