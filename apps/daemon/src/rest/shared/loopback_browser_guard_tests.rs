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

#[test]
fn should_allow_this_instances_own_page() {
    assert!(request_comes_from_this_instance(
        Some("127.0.0.1:6733"),
        Some("http://127.0.0.1:6733")
    ));
    assert!(request_comes_from_this_instance(
        Some("localhost:6733"),
        Some("http://localhost:6733")
    ));
    assert!(request_comes_from_this_instance(
        Some("Localhost:6733"),
        Some("http://localhost:6733")
    ));
    assert!(request_comes_from_this_instance(
        Some("[::1]:6733"),
        Some("http://[::1]:6733")
    ));
}

#[test]
fn should_allow_a_tool_that_sends_no_origin() {
    assert!(request_comes_from_this_instance(
        Some("127.0.0.1:6733"),
        None
    ));
    assert!(request_comes_from_this_instance(None, None));
}

#[test]
fn should_refuse_a_rebound_domain_even_though_it_looks_same_origin() {
    assert!(!request_comes_from_this_instance(
        Some("attacker.example:6733"),
        Some("http://attacker.example:6733")
    ));
    assert!(!request_comes_from_this_instance(
        Some("attacker.example:6733"),
        None
    ));
}

#[test]
fn should_refuse_another_local_web_server() {
    assert!(!request_comes_from_this_instance(
        Some("127.0.0.1:6733"),
        Some("http://localhost:3000")
    ));
    assert!(!request_comes_from_this_instance(
        Some("127.0.0.1:6733"),
        Some("http://127.0.0.1:3000")
    ));
}

#[test]
fn should_refuse_opaque_and_other_scheme_origins() {
    assert!(!request_comes_from_this_instance(
        Some("127.0.0.1:6733"),
        Some("null")
    ));
    assert!(!request_comes_from_this_instance(
        Some("127.0.0.1:6733"),
        Some("https://127.0.0.1:6733")
    ));
    assert!(!request_comes_from_this_instance(
        None,
        Some("http://127.0.0.1:6733")
    ));
}

#[test]
fn should_recognize_only_exact_loopback_names_and_valid_ports() {
    assert!(names_loopback("127.0.0.1"));
    assert!(names_loopback("localhost:1"));
    assert!(names_loopback("Localhost:6733"));
    assert!(names_loopback("[::1]"));
    assert!(names_loopback("[::1]:65535"));
    assert!(!names_loopback("localhost.attacker.example"));
    assert!(!names_loopback("127.0.0.1.attacker.example:6733"));
    assert!(!names_loopback("localhost:"));
    assert!(!names_loopback("localhost:0"));
    assert!(!names_loopback("localhost:65536"));
    assert!(!names_loopback("localhost:+80"));
    assert!(!names_loopback("localhost:80a"));
    assert!(!names_loopback("::1"));
    assert!(!names_loopback("0.0.0.0:6733"));
    assert!(!names_loopback("127.0.0.1:6733:6733"));
    assert!(!names_loopback(""));
}

#[test]
fn should_answer_a_foreign_request_with_forbidden() {
    let mut headers = HeaderMap::new();
    headers.insert(header::HOST, HeaderValue::from_static("attacker.example"));

    let refusal = refusal_for_foreign_request(&headers).expect("the request is refused");

    assert_eq!(refusal.status(), StatusCode::FORBIDDEN);
}

#[test]
fn should_refuse_a_header_that_is_not_text() {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::ORIGIN,
        HeaderValue::from_bytes(&[0xff]).expect("opaque bytes are a valid header value"),
    );

    assert!(refusal_for_foreign_request(&headers).is_some());
}

#[test]
fn should_let_a_request_from_this_instance_proceed() {
    let mut headers = HeaderMap::new();
    headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:6733"));
    headers.insert(
        header::ORIGIN,
        HeaderValue::from_static("http://127.0.0.1:6733"),
    );

    assert!(refusal_for_foreign_request(&headers).is_none());
}

#[test]
fn should_enforce_loopback_host_and_reject_invalid_or_duplicate_host_headers() {
    assert!(refusal_for_non_loopback_host(&HeaderMap::new()).is_none());

    for allowed_host in ["127.0.0.1:6733", "localhost:6733", "[::1]:6733"] {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static(allowed_host));
        assert!(
            refusal_for_non_loopback_host(&headers).is_none(),
            "{allowed_host} should be accepted"
        );
    }

    for rejected_host in [
        "attacker.example:6733",
        "localhost.evil.example",
        "0.0.0.0:6733",
    ] {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static(rejected_host));
        let refusal = refusal_for_non_loopback_host(&headers).expect("host should be refused");
        assert_eq!(refusal.status(), StatusCode::FORBIDDEN);
    }

    let mut non_text_host_headers = HeaderMap::new();
    non_text_host_headers.insert(
        header::HOST,
        HeaderValue::from_bytes(&[0xff]).expect("opaque bytes are a valid header value"),
    );
    assert!(refusal_for_non_loopback_host(&non_text_host_headers).is_some());

    let mut duplicate_host_headers = HeaderMap::new();
    duplicate_host_headers.append(header::HOST, HeaderValue::from_static("127.0.0.1:6733"));
    duplicate_host_headers.append(
        header::HOST,
        HeaderValue::from_static("attacker.example:6733"),
    );
    assert!(refusal_for_non_loopback_host(&duplicate_host_headers).is_some());
}

#[test]
fn should_reject_duplicate_origin_and_sec_fetch_site_headers() {
    let mut duplicate_origin_headers = HeaderMap::new();
    duplicate_origin_headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:6733"));
    duplicate_origin_headers.append(
        header::ORIGIN,
        HeaderValue::from_static("http://127.0.0.1:6733"),
    );
    duplicate_origin_headers.append(
        header::ORIGIN,
        HeaderValue::from_static("https://evil.example"),
    );
    assert!(refusal_for_foreign_request(&duplicate_origin_headers).is_some());

    let mut duplicate_fetch_site_headers = HeaderMap::new();
    duplicate_fetch_site_headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:6733"));
    duplicate_fetch_site_headers.append("sec-fetch-site", HeaderValue::from_static("same-origin"));
    duplicate_fetch_site_headers.append("sec-fetch-site", HeaderValue::from_static("cross-site"));
    assert!(refusal_for_foreign_request(&duplicate_fetch_site_headers).is_some());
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
