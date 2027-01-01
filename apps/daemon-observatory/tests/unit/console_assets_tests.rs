use axum::{body::Body, http::header};
use daemon_observatory::console_assets::{
    CONSOLE_CSS, INDEX_HTML, console_routes, console_stylesheet,
};

/// An inline SVG carrying only a viewBox collapses to 0x0 inside a flex
/// button, which shipped navigation icons as empty circles. Every SVG the
/// console styles must therefore carry an explicit CSS size.
#[test]
fn console_css_sizes_every_styled_svg() {
    assert!(
        CONSOLE_CSS.contains(".navigation-button svg"),
        "console.css is missing a sizing rule for `.navigation-button svg`"
    );
    let navigation_icon_rule = CONSOLE_CSS
        .split(".navigation-button svg")
        .nth(1)
        .expect("navigation icon rule must exist");
    assert!(
        navigation_icon_rule.contains("width:") && navigation_icon_rule.contains("height:"),
        "navigation icon rule must set explicit width and height"
    );
}

/// The console renders no model output anymore, so the shell must not load
/// any render-stack asset or playground script; chat is handed off to Thin
/// Talk through the channel's own link with a menu-bar fallback. The shell
/// carries no scheme, so it cannot send one channel to another's window.
#[test]
fn console_hands_chat_to_thin_talk_without_a_render_stack() {
    for stale_reference in ["/render/", "playground"] {
        assert!(
            !INDEX_HTML.contains(stale_reference),
            "console shell still references the retired `{stale_reference}` surface"
        );
    }
    assert!(
        !INDEX_HTML.contains("astronomical://"),
        "console shell must not hardcode a channel's chat link"
    );
    for thin_talk_handoff in ["open-thin-talk", "Open the chat window", "choose Chat"] {
        assert!(
            INDEX_HTML.contains(thin_talk_handoff),
            "console shell is missing the Thin Talk handoff `{thin_talk_handoff}`"
        );
    }
}

#[tokio::test]
async fn render_assets_are_no_longer_served() {
    use tower::ServiceExt;

    let app = console_routes::<()>();
    let response = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/render/canvas-render.js")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn embedded_responses_forbid_http_caching() {
    let response = console_stylesheet().await;
    let cache_control = response
        .headers()
        .get(header::CACHE_CONTROL)
        .expect("cache-control header must be present");
    assert_eq!(cache_control, "no-store");
}

#[tokio::test]
async fn should_serve_ngram_database_console_route_and_assets() {
    use axum::body::to_bytes;
    use tower::ServiceExt;

    let app = console_routes::<()>();
    for page_path in [
        "/ngram",
        "/ngram/",
        "/ngram/models",
        "/ngram/facts",
        "/ngram/teach",
        "/ngram/sql",
        "/ngram/verify",
        "/ngram/xray",
        "/ngram/ablate",
        "/ngram/shards",
    ] {
        let response = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri(page_path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{page_path}");
        let body = to_bytes(response.into_body(), 256 * 1024).await.unwrap();
        let html = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            html.contains("<title>N-Gram Studio · Astronomical</title>"),
            "expected standalone N-Gram Studio shell for {page_path}"
        );
    }
    for asset_path in [
        "/ngram.css",
        "/ngram-components.css",
        "/ngram-views.css",
        "/ngram-progress.js",
        "/ngram-render.js",
        "/ngram-inspect-render.js",
        "/ngram-activity.js",
        "/ngram-forms.js",
        "/ngram.js",
    ] {
        let response = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .uri(asset_path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            axum::http::StatusCode::OK,
            "{asset_path}"
        );
    }
    // Negative: unknown N-Gram Studio subpaths must return 404.
    let unknown = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/ngram/nonexistent-page")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unknown.status(), axum::http::StatusCode::NOT_FOUND);
}
