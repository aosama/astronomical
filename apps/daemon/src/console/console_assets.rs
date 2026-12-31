//! Embedded single-page admin console served by the daemon.
//!
//! The Observatory console is embedded directly into the `astronomicald` binary
//! through `include_str!` so the daemon has no filesystem dependency and no
//! separate frontend build step. The console shell and its assets live at
//! `apps/daemon/console/` and are reached via `../../console/...`; the console
//! renders no model output — conversations live in Thin Talk, reached through
//! the channel's own chat link the console's chat view offers.

use axum::{Router, body::Body, http::header, response::Response, routing::get};

const INDEX_HTML: &str = include_str!("../../console/index.html");
const CONSOLE_JS: &str = include_str!("../../console/console.js");
const APPEARANCE_JS: &str = include_str!("../../console/appearance.js");
const DOWNLOAD_MODELS_JS: &str = include_str!("../../console/download-models.js");
const DOWNLOAD_MODELS_REVEAL_JS: &str = include_str!("../../console/download-models-reveal.js");
const DOWNLOAD_MODELS_RENDER_JS: &str = include_str!("../../console/download-models-render.js");
const DOWNLOAD_MODELS_GROUPS_JS: &str = include_str!("../../console/download-models-groups.js");
const DOWNLOAD_MODELS_ROW_JS: &str = include_str!("../../console/download-models-row.js");
const DOWNLOAD_MODELS_SUGGESTIONS_JS: &str =
    include_str!("../../console/download-models-suggestions.js");
const DOWNLOAD_MODELS_LINKED_JS: &str = include_str!("../../console/download-models-linked.js");
const DOWNLOAD_MODELS_INSTALLED_JS: &str =
    include_str!("../../console/download-models-installed.js");
const DOWNLOAD_MODELS_INSTALLED_ROWS_JS: &str =
    include_str!("../../console/download-models-installed-rows.js");
const DOWNLOAD_MODELS_VOICE_SAMPLE_JS: &str =
    include_str!("../../console/download-models-voice-sample.js");
const DOWNLOAD_MODELS_REMOVAL_JS: &str = include_str!("../../console/download-models-removal.js");
const DOWNLOAD_MODELS_UPDATES_JS: &str = include_str!("../../console/download-models-updates.js");
const DOWNLOAD_MODELS_QUEUE_JS: &str = include_str!("../../console/download-models-queue.js");
const DOWNLOAD_MODELS_SELECTION_JS: &str =
    include_str!("../../console/download-models-selection.js");
const OVERVIEW_JS: &str = include_str!("../../console/overview.js");
const OVERVIEW_NEXT_STEP_JS: &str = include_str!("../../console/overview-next-step.js");
const OVERVIEW_CSS: &str = include_str!("../../console/overview.css");
const NEURAL_ENGINE_PANEL_MODEL_JS: &str =
    include_str!("../../console/neural-engine-panel-model.js");
const NEURAL_ENGINE_PANEL_JS: &str = include_str!("../../console/neural-engine-panel.js");
const MEMORY_CONTROL_JS: &str = include_str!("../../console/memory-control.js");
const CONNECT_JS: &str = include_str!("../../console/connect.js");
const EXPERTS_JS: &str = include_str!("../../console/experts.js");
const EXPERTS_RENDER_JS: &str = include_str!("../../console/experts-render.js");
const CONFIGURATION_MODEL_JS: &str = include_str!("../../console/configuration-model.js");
const CONFIGURATION_LAYOUT_JS: &str = include_str!("../../console/configuration-layout.js");
const CONFIGURATION_JS: &str = include_str!("../../console/configuration.js");
const CONFIGURATION_CONTROLS_JS: &str = include_str!("../../console/configuration-controls.js");
const CONFIGURATION_PAGES_JS: &str = include_str!("../../console/configuration-pages.js");
const MODELS_DRAWER_JS: &str = include_str!("../../console/models-drawer.js");
const CONFIGURATION_CSS: &str = include_str!("../../console/configuration.css");
const CONSOLE_CSS: &str = include_str!("../../console/console.css");
const DOWNLOAD_MODELS_CSS: &str = include_str!("../../console/download-models.css");
const EXPERTS_CSS: &str = include_str!("../../console/experts.css");
const MEMORY_PAGE_JS: &str = include_str!("../../console/memory-page.js");
const MEMORY_PAGE_IMAGE_JS: &str = include_str!("../../console/memory-page-image.js");
const OVERVIEW_RIGHT_NOW_JS: &str = include_str!("../../console/overview-right-now.js");
const MEMORY_PAGE_CSS: &str = include_str!("../../console/memory-page.css");
const CLIENTS_JS: &str = include_str!("../../console/clients.js");
const CLIENTS_CSS: &str = include_str!("../../console/clients.css");
const NGRAM_HTML: &str = include_str!("../../console/ngram.html");
const NGRAM_CSS: &str = include_str!("../../console/ngram.css");
const NGRAM_COMPONENTS_CSS: &str = include_str!("../../console/ngram-components.css");
const NGRAM_VIEWS_CSS: &str = include_str!("../../console/ngram-views.css");
const NGRAM_PROGRESS_JS: &str = include_str!("../../console/ngram-progress.js");
const NGRAM_RENDER_JS: &str = include_str!("../../console/ngram-render.js");
const NGRAM_INSPECT_RENDER_JS: &str = include_str!("../../console/ngram-inspect-render.js");
const NGRAM_ACTIVITY_JS: &str = include_str!("../../console/ngram-activity.js");
const NGRAM_FORMS_JS: &str = include_str!("../../console/ngram-forms.js");
const NGRAM_JS: &str = include_str!("../../console/ngram.js");

const HTML_CONTENT_TYPE: &str = "text/html; charset=utf-8";
const JAVASCRIPT_CONTENT_TYPE: &str = "application/javascript; charset=utf-8";
const CSS_CONTENT_TYPE: &str = "text/css; charset=utf-8";

/// Every address that serves the Observatory shell: each page's own, and the
/// retired ones, which console.js sends on to the page that replaced them.
fn console_page_routes<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/", get(console_index))
        .route("/overview", get(console_index))
        .route("/chat", get(console_index))
        // The Model page was folded into Overview; its old address still serves
        // the shell, and console.js opens Overview from it.
        .route("/model", get(console_index))
        .route("/experts", get(console_index))
        // The Memory page was merged into Under the hood; its old address still
        // serves the shell, and console.js opens Under the hood from it.
        .route("/memory", get(console_index))
        .route("/models", get(console_index))
        .route("/download-models", get(console_index))
        // The page was renamed Download; its old address still serves
        // the shell, and console.js opens the Download page from it.
        .route("/library", get(console_index))
        .route("/connect", get(console_index))
        .route("/clients", get(console_index))
        .route("/settings", get(console_index))
        // Per-model configuration moved onto /models; /tuning still serves the
        // shell and console.js opens /models from it.
        .route("/tuning", get(console_index))
        // The Configuration page was split into Settings and Models; its old address
        // still serves the shell, and console.js opens Settings from it.
        .route("/configuration", get(console_index))
}

/// Standalone multi-page N-Gram Studio console routes served directly by the daemon.
fn ngram_console_routes<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/ngram", get(ngram_console_index))
        .route("/ngram/", get(ngram_console_index))
        .route("/ngram/models", get(ngram_console_index))
        .route("/ngram/facts", get(ngram_console_index))
        .route("/ngram/teach", get(ngram_console_index))
        .route("/ngram/sql", get(ngram_console_index))
        .route("/ngram/verify", get(ngram_console_index))
        .route("/ngram/xray", get(ngram_console_index))
        .route("/ngram/ablate", get(ngram_console_index))
        .route("/ngram/shards", get(ngram_console_index))
}

/// Returns the Observatory and N-Gram Studio console routes, ready to merge into any daemon
/// `Router` without repeating asset routes across every builder variant.
pub(crate) fn console_routes<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    console_page_routes()
        .merge(ngram_console_routes())
        .merge(console_download_asset_routes())
        .merge(console_view_asset_routes())
}

fn console_download_asset_routes<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/download-models.js", get(download_models_script))
        .route(
            "/download-models-reveal.js",
            get(download_models_reveal_script),
        )
        .route(
            "/download-models-render.js",
            get(download_models_render_script),
        )
        .route(
            "/download-models-groups.js",
            get(download_models_groups_script),
        )
        .route("/download-models-row.js", get(download_models_row_script))
        .route(
            "/download-models-suggestions.js",
            get(download_models_suggestions_script),
        )
        .route(
            "/download-models-linked.js",
            get(download_models_linked_script),
        )
        .route(
            "/download-models-installed.js",
            get(download_models_installed_script),
        )
        .route(
            "/download-models-installed-rows.js",
            get(download_models_installed_rows_script),
        )
        .route(
            "/download-models-voice-sample.js",
            get(download_models_voice_sample_script),
        )
        .route(
            "/download-models-removal.js",
            get(download_models_removal_script),
        )
        .route(
            "/download-models-updates.js",
            get(download_models_updates_script),
        )
        .route(
            "/download-models-queue.js",
            get(download_models_queue_script),
        )
        .route(
            "/download-models-selection.js",
            get(download_models_selection_script),
        )
        .route("/download-models.css", get(download_models_stylesheet))
}

fn console_view_asset_routes<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/configuration-model.js", get(configuration_model_script))
        .route("/configuration-layout.js", get(configuration_layout_script))
        .route("/configuration.js", get(configuration_script))
        .route(
            "/configuration-controls.js",
            get(configuration_controls_script),
        )
        .route("/configuration-pages.js", get(configuration_pages_script))
        .route("/models-drawer.js", get(models_drawer_script))
        .route("/configuration.css", get(configuration_stylesheet))
        .route("/console.js", get(console_script))
        .route("/appearance.js", get(appearance_script))
        .route("/overview.js", get(overview_script))
        .route("/overview-next-step.js", get(overview_next_step_script))
        .route("/overview.css", get(overview_stylesheet))
        .route(
            "/neural-engine-panel-model.js",
            get(neural_engine_panel_model_script),
        )
        .route("/neural-engine-panel.js", get(neural_engine_panel_script))
        .route("/memory-control.js", get(memory_control_script))
        .route("/connect.js", get(connect_script))
        .route("/experts.js", get(experts_script))
        .route("/experts-render.js", get(experts_render_script))
        .route("/console.css", get(console_stylesheet))
        .route("/experts.css", get(experts_stylesheet))
        .route("/memory-page.js", get(memory_page_script))
        .route("/memory-page-image.js", get(memory_page_image_script))
        .route("/overview-right-now.js", get(overview_right_now_script))
        .route("/memory-page.css", get(memory_page_stylesheet))
        .route("/clients.js", get(clients_script))
        .route("/clients.css", get(clients_stylesheet))
        .route("/ngram.css", get(ngram_stylesheet))
        .route("/ngram-components.css", get(ngram_components_stylesheet))
        .route("/ngram-views.css", get(ngram_views_stylesheet))
        .route("/ngram-progress.js", get(ngram_progress_script))
        .route("/ngram-render.js", get(ngram_render_script))
        .route("/ngram-inspect-render.js", get(ngram_inspect_render_script))
        .route("/ngram-activity.js", get(ngram_activity_script))
        .route("/ngram-forms.js", get(ngram_forms_script))
        .route("/ngram.js", get(ngram_script))
}

/// `GET /` — the Observatory single-page shell. References the per-view scripts and
/// `/console.css`, each served from this module, so a browser loads behavior and
/// styling with no build step.
pub(crate) async fn console_index() -> Response {
    embedded_text_response(INDEX_HTML, HTML_CONTENT_TYPE)
}

/// `GET /console.js` — the Observatory behavior (vanilla JavaScript, no
/// framework, no build step).
pub(crate) async fn console_script() -> Response {
    embedded_text_response(CONSOLE_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /appearance.js` — the light, dark or follow-the-Mac palette choice.
pub(crate) async fn appearance_script() -> Response {
    embedded_text_response(APPEARANCE_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn download_models_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /download-models-reveal.js` — asks the daemon to select a model's
/// folder in Finder for the Models page's Show in Finder actions.
pub(crate) async fn download_models_reveal_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_REVEAL_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn download_models_render_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_RENDER_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn download_models_groups_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_GROUPS_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn download_models_row_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_ROW_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn download_models_linked_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_LINKED_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn download_models_installed_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_INSTALLED_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn download_models_removal_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_REMOVAL_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /download-models-updates.js` — Hugging Face model update checks and
/// permission dialog for the Models and Download pages.
pub(crate) async fn download_models_updates_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_UPDATES_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /download-models-selection.js` — keeps the Models page's text
/// selectable while a download runs.
pub(crate) async fn download_models_selection_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_SELECTION_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /download-models-suggestions.js` — the Models page's suggestions for
/// this Mac and the folding of a model's builds under its lead.
pub(crate) async fn download_models_suggestions_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_SUGGESTIONS_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /download-models-installed-rows.js` — the rows of On this Mac, with
/// their column names, status and ⋯ menu.
pub(crate) async fn download_models_installed_rows_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_INSTALLED_ROWS_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /download-models-voice-sample.js` — plays a read-aloud model's
/// sample from its speaker icon on On this Mac.
pub(crate) async fn download_models_voice_sample_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_VOICE_SAMPLE_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /download-models-queue.js` — the Models page's download list.
pub(crate) async fn download_models_queue_script() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_QUEUE_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn overview_script() -> Response {
    embedded_text_response(OVERVIEW_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /overview-next-step.js` — Home's one next step, the engine's first
/// model suggestion.
pub(crate) async fn overview_next_step_script() -> Response {
    embedded_text_response(OVERVIEW_NEXT_STEP_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /overview.css` — the Overview view's layout and colours.
pub(crate) async fn overview_stylesheet() -> Response {
    embedded_text_response(OVERVIEW_CSS, CSS_CONTENT_TYPE)
}

pub(crate) async fn neural_engine_panel_model_script() -> Response {
    embedded_text_response(NEURAL_ENGINE_PANEL_MODEL_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn neural_engine_panel_script() -> Response {
    embedded_text_response(NEURAL_ENGINE_PANEL_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn memory_control_script() -> Response {
    embedded_text_response(MEMORY_CONTROL_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /connect.js` — the connection material that teaches a user how to point an
/// OpenAI-compatible coding agent at this Mac. It derives every published value from
/// the console origin, so a copied sample matches the port the running instance
/// actually listens on rather than a port baked in when the sample was written.
pub(crate) async fn connect_script() -> Response {
    embedded_text_response(CONNECT_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn experts_script() -> Response {
    embedded_text_response(EXPERTS_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn experts_render_script() -> Response {
    embedded_text_response(EXPERTS_RENDER_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn configuration_model_script() -> Response {
    embedded_text_response(CONFIGURATION_MODEL_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn configuration_script() -> Response {
    embedded_text_response(CONFIGURATION_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn configuration_layout_script() -> Response {
    embedded_text_response(CONFIGURATION_LAYOUT_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn configuration_controls_script() -> Response {
    embedded_text_response(CONFIGURATION_CONTROLS_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn configuration_pages_script() -> Response {
    embedded_text_response(CONFIGURATION_PAGES_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn models_drawer_script() -> Response {
    embedded_text_response(MODELS_DRAWER_JS, JAVASCRIPT_CONTENT_TYPE)
}

pub(crate) async fn configuration_stylesheet() -> Response {
    embedded_text_response(CONFIGURATION_CSS, CSS_CONTENT_TYPE)
}

/// `GET /experts.css` — the Experts view styling (library bar, layer rows,
/// session totals, and the measurement disclosure).
pub(crate) async fn experts_stylesheet() -> Response {
    embedded_text_response(EXPERTS_CSS, CSS_CONTENT_TYPE)
}

/// `GET /memory-page.js` — Under the hood's reply summary: the headline,
/// the plain facts and the per-token strip, with the Mac's memory bar and the
/// kernel wire limit in its developer details.
pub(crate) async fn memory_page_script() -> Response {
    embedded_text_response(MEMORY_PAGE_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /memory-page-image.js` — draws the picture Copy as image makes on
/// Under the hood and on Home.
pub(crate) async fn memory_page_image_script() -> Response {
    embedded_text_response(MEMORY_PAGE_IMAGE_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /overview-right-now.js` — Home's "Right now" card: the model, the
/// memory limit and the speed in one plain sentence.
pub(crate) async fn overview_right_now_script() -> Response {
    embedded_text_response(OVERVIEW_RIGHT_NOW_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /memory-page.css` — Under the hood's reply summary and developer
/// details; the file keeps the name of the Memory page it began as.
pub(crate) async fn memory_page_stylesheet() -> Response {
    embedded_text_response(MEMORY_PAGE_CSS, CSS_CONTENT_TYPE)
}

/// `GET /console.css` — the Observatory dark-mode styling with large fonts.
pub(crate) async fn console_stylesheet() -> Response {
    embedded_text_response(CONSOLE_CSS, CSS_CONTENT_TYPE)
}

pub(crate) async fn download_models_stylesheet() -> Response {
    embedded_text_response(DOWNLOAD_MODELS_CSS, CSS_CONTENT_TYPE)
}

/// `GET /clients.js` — live OS-verified local client activity monitor and controls.
pub(crate) async fn clients_script() -> Response {
    embedded_text_response(CLIENTS_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /clients.css` — styling for the Clients & Activity view.
pub(crate) async fn clients_stylesheet() -> Response {
    embedded_text_response(CLIENTS_CSS, CSS_CONTENT_TYPE)
}

/// `GET /ngram` and `/ngram/*` — standalone purpose-built N-Gram Studio console shell.
pub(crate) async fn ngram_console_index() -> Response {
    embedded_text_response(NGRAM_HTML, HTML_CONTENT_TYPE)
}

/// `GET /ngram.css` — shell layout and progress dock styling for N-Gram Studio.
pub(crate) async fn ngram_stylesheet() -> Response {
    embedded_text_response(NGRAM_CSS, CSS_CONTENT_TYPE)
}

/// `GET /ngram-components.css` — shared cards, forms, pills, and dialog styles for N-Gram Studio.
pub(crate) async fn ngram_components_stylesheet() -> Response {
    embedded_text_response(NGRAM_COMPONENTS_CSS, CSS_CONTENT_TYPE)
}

/// `GET /ngram-views.css` — view-specific styles for facts, inspect, ablation, and teach reports.
pub(crate) async fn ngram_views_stylesheet() -> Response {
    embedded_text_response(NGRAM_VIEWS_CSS, CSS_CONTENT_TYPE)
}

/// `GET /ngram-progress.js` — pure stage-weighted progress, ETA smoothing, and verification
/// reply formatting helpers for N-Gram Studio.
pub(crate) async fn ngram_progress_script() -> Response {
    embedded_text_response(NGRAM_PROGRESS_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /ngram-render.js` — pure presentation models and DOM builders for N-Gram Studio.
pub(crate) async fn ngram_render_script() -> Response {
    embedded_text_response(NGRAM_RENDER_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /ngram-inspect-render.js` — pure Verify, X-Ray, Ablation, and Shard DOM builders.
pub(crate) async fn ngram_inspect_render_script() -> Response {
    embedded_text_response(NGRAM_INSPECT_RENDER_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /ngram-activity.js` — live operation progress dock and NDJSON stream transport.
pub(crate) async fn ngram_activity_script() -> Response {
    embedded_text_response(NGRAM_ACTIVITY_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /ngram-forms.js` — form validation, dialog light-dismiss, and control wiring.
pub(crate) async fn ngram_forms_script() -> Response {
    embedded_text_response(NGRAM_FORMS_JS, JAVASCRIPT_CONTENT_TYPE)
}

/// `GET /ngram.js` — standalone multi-page router and controller for N-Gram Studio.
pub(crate) async fn ngram_script() -> Response {
    embedded_text_response(NGRAM_JS, JAVASCRIPT_CONTENT_TYPE)
}

fn embedded_text_response(body: &'static str, content_type: &'static str) -> Response {
    let mut response = Response::new(Body::from(body));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static(content_type),
    );
    // Embedded assets change with every released binary, so a browser-held copy always
    // shows stale UI; forbid HTTP caching outright rather than managing revalidation.
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
