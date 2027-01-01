//! One extra fact on a report: a fixed name with a value that is a number
//! or one of a fixed set of words, never text taken from an error or a log.

use serde::Serialize;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ReportFact {
    /// The name the developers group by, such as `engine_exit`.
    pub key: &'static str,
    /// The words the person reads before the value, such as "Engine exit".
    #[serde(skip)]
    pub label: &'static str,
    pub value: String,
}

impl ReportFact {
    pub fn new(key: &'static str, label: &'static str, value: impl Into<String>) -> Self {
        Self {
            key,
            label,
            value: value.into(),
        }
    }

    pub fn readable_line(&self) -> String {
        format!("{}: {}", self.label, self.value)
    }
}
