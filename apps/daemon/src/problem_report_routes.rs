//! Wiring for problem reports: which routes serve them, behind which guard,
//! and how the desk is registered as the place failures are reported to.
//! Kept apart from `application` so the core router stays readable.

use std::sync::Arc;

use axum::{
    Router,
    routing::{get, post},
};
use download_catalog::DownloadCatalog;

use crate::application::ApplicationState;

/// The problem report endpoints (see `rest::problem_reports`).
pub(crate) fn problem_report_routes(router: Router<ApplicationState>) -> Router<ApplicationState> {
    let problem_report_router = Router::new()
        .route(
            "/v1/problem-reports",
            get(crate::rest::problem_reports::list_problem_reports)
                .post(crate::rest::problem_reports::start_person_report),
        )
        .route(
            "/v1/problem-reports/{report_number}/dismiss",
            post(crate::rest::problem_reports::dismiss_problem_report),
        )
        // Sending a report and changing what is shared answer only the chat
        // window, this instance's Observatory page and tools that send no
        // Origin. The chat window's CORS rule also admits any page served
        // from a loopback port, which must not switch sharing on or send a
        // waiting report.
        .route_layer(axum::middleware::from_fn(
            crate::rest::loopback_browser_guard::refuse_foreign_browser_requests_except_thin_talk,
        ));
    router.merge(problem_report_router)
}

/// The desk every instance gets, registered as the place failures are
/// reported to. The Mac App Store build has it too: a report is only shown
/// to the person, so there is nothing for that build's privacy answers to
/// declare.
pub(crate) fn registered_problem_report_desk(
    download_catalog: &DownloadCatalog,
) -> Arc<crate::problem_reports::ProblemReportDesk> {
    let problem_report_desk = Arc::new(crate::problem_reports::ProblemReportDesk::default());
    crate::problem_reports::register_report_sink(
        Arc::clone(&problem_report_desk),
        download_catalog,
    );
    problem_report_desk
}
