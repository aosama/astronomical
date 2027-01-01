//! One problem report: the fixed fields, and the lines the person reads and
//! may copy.

use serde::Serialize;

use super::{CatalogModelName, MacDescription, ProblemKind, ReportFact};

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProblemReport {
    pub app_version: String,
    pub mac: MacDescription,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<CatalogModelName>,
    pub problem: ProblemKind,
    /// What explains the problem: fixed names with numbers or fixed words.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub facts: Vec<ReportFact>,
    /// What the engine did just before, oldest first, as fixed phrases with
    /// numbers ("12 s before: model loaded").
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub recent_events: Vec<String>,
}

impl ProblemReport {
    /// The report as the person reads and copies it, one field per line,
    /// holding every value of the report and nothing else.
    pub fn readable_lines(&self) -> Vec<String> {
        let mut readable_lines = vec![
            format!("App: Astronomical {}", self.app_version),
            format!("Mac: {}", self.mac.display_text()),
        ];
        if let Some(model) = &self.model {
            readable_lines.push(format!("Model: {}", model.display_text()));
        }
        readable_lines.push(format!("Problem: {}", self.problem.plain_description()));
        for fact in &self.facts {
            readable_lines.push(fact.readable_line());
        }
        if !self.recent_events.is_empty() {
            readable_lines.push("Before this:".to_owned());
            for recent_event in &self.recent_events {
                readable_lines.push(format!("  {recent_event}"));
            }
        }
        readable_lines
    }
}

#[cfg(test)]
#[path = "problem_report_tests.rs"]
mod problem_report_tests;
