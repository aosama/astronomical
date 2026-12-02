//! Problem reports: the short, fixed-shape reports a person may copy or post
//! themselves when something goes wrong (issue #2413).
//!
//! A report is built from fixed fields: the app version, the Mac's chip,
//! memory and macOS version, a catalog model id, the kind of problem, facts
//! that are fixed names with numbers or fixed words (the failed step, its
//! code, how the engine stopped), and the engine's last few events as fixed
//! phrases with numbers. It never carries text from an error, a log line, a
//! prompt or a path, so there is nothing personal for a scrubber to miss. A
//! model that is not in the download catalog is named only as such, because a
//! folder or model someone made themselves can carry a personal name.
//!
//! Nothing here touches the network, and nothing in the engine sends a
//! report anywhere. Until 2026-11-30 a report could be posted to a hosted
//! error service on the person's press; that was removed so the app sends
//! nothing about itself at all. The chat app shows the report in full and
//! the person copies it, or opens a GitHub issue or the Discord help channel
//! with it, in their own browser and under their own name.

mod catalog_model_name;
mod flight_recorder;
mod mac_description;
mod problem_kind;
mod problem_report;
mod problem_report_desk;
mod report_fact;
mod report_sink;
mod waiting_reports;

pub(crate) use catalog_model_name::CatalogModelName;
pub(crate) use flight_recorder::{
    FlightEvent, recent_flight_event_lines, record_flight_event, record_model_load_start,
};
pub(crate) use mac_description::MacDescription;
pub(crate) use problem_kind::ProblemKind;
pub(crate) use problem_report::ProblemReport;
pub(crate) use problem_report_desk::ProblemReportDesk;
pub(crate) use report_fact::ReportFact;
pub(crate) use report_sink::{
    person_report, register_report_sink, report_download_failure, report_model_load_failure,
    report_reply_failure, report_worker_exit,
};
pub(crate) use waiting_reports::{WaitingProblemReport, WaitingReports};
