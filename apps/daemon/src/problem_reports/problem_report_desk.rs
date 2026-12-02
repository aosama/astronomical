//! The desk a problem report passes over: it waits here, in memory, until
//! the person has dealt with it. The desk sends nothing and stores nothing
//! on disk; what happens to a report is decided by the person, on the screen
//! that shows it in full.

use super::{ProblemReport, WaitingProblemReport, WaitingReports};

#[derive(Debug, Default)]
pub(crate) struct ProblemReportDesk {
    waiting_reports: WaitingReports,
}

impl ProblemReportDesk {
    pub(crate) fn waiting(&self) -> Vec<WaitingProblemReport> {
        self.waiting_reports.waiting()
    }

    /// Holds a report the engine made about a failure, for the person to
    /// read. The same failure repeating waits once.
    pub(crate) fn offer(&self, report: ProblemReport) {
        self.waiting_reports.offer(report);
    }

    /// Holds a report the person asked for from Settings and returns it with
    /// its number, so their screen can show it straight away.
    pub(crate) fn offer_from_person(&self, report: ProblemReport) -> WaitingProblemReport {
        let report_number = self.waiting_reports.offer(report.clone());
        WaitingProblemReport {
            report_number,
            report,
        }
    }

    /// Lets go of a report the person has finished with; false when it was
    /// already gone.
    pub(crate) fn dismiss(&self, report_number: u64) -> bool {
        self.waiting_reports.take(report_number).is_some()
    }
}

#[cfg(test)]
#[path = "problem_report_desk_tests.rs"]
mod problem_report_desk_tests;
