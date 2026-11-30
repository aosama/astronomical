//! The local API the chat app uses for problem reports. The engine only
//! shows reports; it sends none.
//!
//! - `GET /v1/problem-reports`: the reports waiting for the person, each as
//!   the lines they read.
//! - `POST /v1/problem-reports`: the person chose "Report a problem"; answers
//!   with the report describing this Mac and app, for them to copy or post.
//! - `POST /v1/problem-reports/{report_number}/dismiss`: the person has
//!   finished with a report.

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Serialize;

use crate::application::ApplicationState;

#[derive(Serialize)]
struct WaitingReportView {
    report_number: u64,
    readable_lines: Vec<String>,
}

#[derive(Serialize)]
struct ProblemReportsView {
    waiting: Vec<WaitingReportView>,
}

#[derive(Serialize)]
struct DismissAnswer {
    status: &'static str,
}

pub(crate) async fn list_problem_reports(
    State(application_state): State<ApplicationState>,
) -> Response {
    let problem_report_desk = &application_state.problem_report_desk;
    let mut waiting = Vec::new();
    for waiting_report in problem_report_desk.waiting() {
        waiting.push(WaitingReportView {
            report_number: waiting_report.report_number,
            readable_lines: waiting_report.report.readable_lines(),
        });
    }
    Json(ProblemReportsView { waiting }).into_response()
}

/// The person chose "Report a problem": builds a report from the same fixed
/// fields the engine's own reports use and holds it until they dismiss it.
pub(crate) async fn start_person_report(
    State(application_state): State<ApplicationState>,
) -> Response {
    let problem_report_desk = &application_state.problem_report_desk;
    let ready_model_id = application_state
        .generation_executor
        .worker_health_snapshot()
        .ready_model_id;
    let Some(person_report) = crate::problem_reports::person_report(ready_model_id.as_deref())
    else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "problem reports are unavailable",
        )
            .into_response();
    };
    let waiting_report = problem_report_desk.offer_from_person(person_report);
    Json(WaitingReportView {
        report_number: waiting_report.report_number,
        readable_lines: waiting_report.report.readable_lines(),
    })
    .into_response()
}

pub(crate) async fn dismiss_problem_report(
    State(application_state): State<ApplicationState>,
    Path(report_number): Path<u64>,
) -> Response {
    let problem_report_desk = &application_state.problem_report_desk;
    if problem_report_desk.dismiss(report_number) {
        return Json(DismissAnswer {
            status: "dismissed",
        })
        .into_response();
    }
    let answer = DismissAnswer {
        status: "not_waiting",
    };
    (StatusCode::NOT_FOUND, Json(answer)).into_response()
}
