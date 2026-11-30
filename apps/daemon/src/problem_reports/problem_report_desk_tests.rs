//! The desk holds reports for the person and does nothing else with them.

use super::ProblemReportDesk;
use crate::problem_reports::{MacDescription, ProblemKind, ProblemReport};

fn report_of_kind(problem: ProblemKind) -> ProblemReport {
    ProblemReport {
        app_version: "0.2.140".to_owned(),
        mac: MacDescription {
            chip_name: "Apple M5 Pro".to_owned(),
            memory_gb: 48,
            macos_version: "27.2".to_owned(),
        },
        model: None,
        problem,
        facts: Vec::new(),
        recent_events: Vec::new(),
    }
}

#[test]
fn should_hold_an_offered_report_until_the_person_dismisses_it() {
    let desk = ProblemReportDesk::default();
    desk.offer(report_of_kind(ProblemKind::ModelLoadFailed));
    let waiting = desk.waiting();
    assert_eq!(waiting.len(), 1);
    assert_eq!(waiting[0].report.problem, ProblemKind::ModelLoadFailed);

    assert!(desk.dismiss(waiting[0].report_number));
    assert!(desk.waiting().is_empty());
}

#[test]
fn should_refuse_to_dismiss_a_report_twice_or_one_that_never_waited() {
    let desk = ProblemReportDesk::default();
    desk.offer(report_of_kind(ProblemKind::ReplyOutOfMemory));
    let report_number = desk.waiting()[0].report_number;

    assert!(desk.dismiss(report_number));
    assert!(!desk.dismiss(report_number));
    assert!(!desk.dismiss(report_number + 41));
}

#[test]
fn should_hold_nothing_when_nothing_was_offered() {
    assert!(ProblemReportDesk::default().waiting().is_empty());
}

#[test]
fn should_hand_back_a_report_the_person_asked_for_under_the_number_it_waits_by() {
    let desk = ProblemReportDesk::default();
    let person_report = desk.offer_from_person(report_of_kind(ProblemKind::ReportedByPerson));

    let waiting = desk.waiting();
    assert_eq!(waiting.len(), 1);
    assert_eq!(waiting[0].report_number, person_report.report_number);
    assert_eq!(waiting[0].report, person_report.report);
}

#[test]
fn should_keep_one_report_when_the_same_failure_is_offered_again() {
    let desk = ProblemReportDesk::default();
    desk.offer(report_of_kind(ProblemKind::DownloadChecksumMismatch));
    desk.offer(report_of_kind(ProblemKind::DownloadChecksumMismatch));
    assert_eq!(desk.waiting().len(), 1);
}
