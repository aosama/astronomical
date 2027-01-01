use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};

use super::{
    THIN_TALK_CANVAS_ORIGIN, is_allowed_canvas_cors_origin, names_loopback,
    refusal_for_foreign_request, refusal_for_non_loopback_host, refusal_unless_from,
    request_comes_from_this_instance,
};

fn request_parts_with_host(host_headers: &[&str]) -> axum::http::request::Parts {
    let mut request_builder = Request::builder().uri("/v1/models");
    for host_header in host_headers {
        request_builder = request_builder.header(header::HOST, *host_header);
    }
    request_builder
        .body(())
        .expect("the synthetic request should be valid")
        .into_parts()
        .0
}

fn headers_from(entries: &[(&'static str, &'static str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (header_name, header_text) in entries {
        headers.append(*header_name, HeaderValue::from_static(header_text));
    }
    headers
}

#[test]
fn should_validate_loopback_hostnames_ports_and_same_instance_origins() {
    for valid_loopback in [
        "127.0.0.1",
        "localhost:1",
        "Localhost:6733",
        "[::1]",
        "[::1]:65535",
    ] {
        assert!(names_loopback(valid_loopback), "{valid_loopback} must pass");
    }
    for invalid_loopback in [
        "localhost.attacker.example",
        "127.0.0.1.attacker.example:6733",
        "localhost:",
        "localhost:0",
        "localhost:65536",
        "localhost:+80",
        "localhost:80a",
        "::1",
        "0.0.0.0:6733",
        "127.0.0.1:6733:6733",
        "",
    ] {
        assert!(
            !names_loopback(invalid_loopback),
            "{invalid_loopback} must fail"
        );
    }

    for (host, origin) in [
        (Some("127.0.0.1:6733"), Some("http://127.0.0.1:6733")),
        (Some("localhost:6733"), Some("http://localhost:6733")),
        (Some("Localhost:6733"), Some("http://localhost:6733")),
        (Some("[::1]:6733"), Some("http://[::1]:6733")),
        (Some("127.0.0.1:6733"), None),
        (None, None),
    ] {
        assert!(request_comes_from_this_instance(host, origin));
    }

    for (host, origin) in [
        (
            Some("attacker.example:6733"),
            Some("http://attacker.example:6733"),
        ),
        (Some("attacker.example:6733"), None),
        (Some("127.0.0.1:6733"), Some("http://localhost:3000")),
        (Some("127.0.0.1:6733"), Some("http://127.0.0.1:3000")),
        (Some("127.0.0.1:6733"), Some("null")),
        (Some("127.0.0.1:6733"), Some("https://127.0.0.1:6733")),
        (None, Some("http://127.0.0.1:6733")),
    ] {
        assert!(!request_comes_from_this_instance(host, origin));
    }
}

#[test]
fn should_enforce_loopback_host_and_reject_foreign_non_text_or_duplicate_headers() {
    assert!(refusal_for_non_loopback_host(&HeaderMap::new()).is_none());
    for allowed_host in ["127.0.0.1:6733", "localhost:6733", "[::1]:6733"] {
        assert!(refusal_for_non_loopback_host(&headers_from(&[("host", allowed_host)])).is_none());
    }
    for rejected_host in [
        "attacker.example:6733",
        "localhost.evil.example",
        "0.0.0.0:6733",
    ] {
        let refusal = refusal_for_non_loopback_host(&headers_from(&[("host", rejected_host)]))
            .expect("host should be refused");
        assert_eq!(refusal.status(), StatusCode::FORBIDDEN);
    }

    let mut non_text_host = HeaderMap::new();
    non_text_host.insert(
        header::HOST,
        HeaderValue::from_bytes(&[0xff]).expect("opaque"),
    );
    assert!(refusal_for_non_loopback_host(&non_text_host).is_some());
    assert!(
        refusal_for_non_loopback_host(&headers_from(&[
            ("host", "127.0.0.1:6733"),
            ("host", "attacker.example:6733"),
        ]))
        .is_some()
    );

    let same_instance = headers_from(&[
        ("host", "127.0.0.1:6733"),
        ("origin", "http://127.0.0.1:6733"),
    ]);
    assert!(refusal_for_foreign_request(&same_instance).is_none());
    assert_eq!(
        refusal_for_foreign_request(&headers_from(&[("host", "attacker.example")]))
            .expect("foreign host refused")
            .status(),
        StatusCode::FORBIDDEN
    );

    let mut non_text_origin = HeaderMap::new();
    non_text_origin.insert(
        header::ORIGIN,
        HeaderValue::from_bytes(&[0xff]).expect("opaque"),
    );
    assert!(refusal_for_foreign_request(&non_text_origin).is_some());
    assert!(
        refusal_for_foreign_request(&headers_from(&[
            ("host", "127.0.0.1:6733"),
            ("origin", "http://127.0.0.1:6733"),
            ("origin", "https://evil.example"),
        ]))
        .is_some()
    );
    assert!(
        refusal_for_foreign_request(&headers_from(&[
            ("host", "127.0.0.1:6733"),
            ("sec-fetch-site", "same-origin"),
            ("sec-fetch-site", "cross-site"),
        ]))
        .is_some()
    );
}

#[test]
fn should_enforce_sec_fetch_site_while_still_admitting_thin_talk_on_loopback() {
    for allowed_fetch_site in [None, Some("same-origin"), Some("none")] {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:6733"));
        if let Some(fetch_site) = allowed_fetch_site {
            headers.insert("sec-fetch-site", HeaderValue::from_static(fetch_site));
        }
        assert!(refusal_for_foreign_request(&headers).is_none());
    }

    for rejected_fetch_site in ["cross-site", "same-site", "unknown"] {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:6733"));
        headers.insert(
            "sec-fetch-site",
            HeaderValue::from_static(rejected_fetch_site),
        );
        assert!(
            refusal_for_foreign_request(&headers).is_some(),
            "{rejected_fetch_site} should be refused"
        );
    }

    let mut thin_talk_headers = HeaderMap::new();
    thin_talk_headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:6733"));
    thin_talk_headers.insert(
        header::ORIGIN,
        HeaderValue::from_static(THIN_TALK_CANVAS_ORIGIN),
    );
    thin_talk_headers.insert("sec-fetch-site", HeaderValue::from_static("cross-site"));
    assert!(refusal_unless_from(&thin_talk_headers, &[THIN_TALK_CANVAS_ORIGIN]).is_none());
    assert!(refusal_for_foreign_request(&thin_talk_headers).is_some());

    let mut rebound_thin_talk_headers = thin_talk_headers.clone();
    rebound_thin_talk_headers.insert(
        header::HOST,
        HeaderValue::from_static("attacker.example:6733"),
    );
    assert!(refusal_unless_from(&rebound_thin_talk_headers, &[THIN_TALK_CANVAS_ORIGIN]).is_some());
}

#[test]
fn should_restrict_canvas_cors_to_thin_talk_and_same_instance_loopback() {
    let thin_talk_origin = HeaderValue::from_static(THIN_TALK_CANVAS_ORIGIN);
    assert!(is_allowed_canvas_cors_origin(
        &thin_talk_origin,
        &request_parts_with_host(&[])
    ));
    assert!(is_allowed_canvas_cors_origin(
        &thin_talk_origin,
        &request_parts_with_host(&["127.0.0.1:6733"])
    ));
    assert!(!is_allowed_canvas_cors_origin(
        &thin_talk_origin,
        &request_parts_with_host(&["attacker.example:6733"])
    ));
    assert!(!is_allowed_canvas_cors_origin(
        &thin_talk_origin,
        &request_parts_with_host(&["127.0.0.1:6733", "attacker.example:6733"])
    ));

    for (host, origin) in [
        ("127.0.0.1:6733", "http://127.0.0.1:6733"),
        ("localhost:6733", "http://localhost:6733"),
        ("[::1]:6733", "http://[::1]:6733"),
    ] {
        assert!(is_allowed_canvas_cors_origin(
            &HeaderValue::from_static(origin),
            &request_parts_with_host(&[host])
        ));
    }

    for (hosts, origin) in [
        (&["127.0.0.1:6733"][..], "http://127.0.0.1:5173"),
        (&["127.0.0.1:6733"][..], "http://localhost:6733"),
        (&[][..], "http://127.0.0.1:5173"),
        (&["127.0.0.1:6733"][..], "https://example.com"),
        (&["127.0.0.1:6733"][..], "http://localhost.evil.example"),
    ] {
        assert!(
            !is_allowed_canvas_cors_origin(
                &HeaderValue::from_static(origin),
                &request_parts_with_host(hosts)
            ),
            "{origin} against {hosts:?} must be denied"
        );
    }
}
