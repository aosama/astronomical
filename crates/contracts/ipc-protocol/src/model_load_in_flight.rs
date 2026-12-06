//! Which model is loading, reported while the status alone cannot say.

use serde::{Deserialize, Serialize};

/// Sent when a load starts, updated as discrete load stages finish, and cleared
/// when readiness or failure ends the load.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLoadInFlight {
    /// The model being loaded, which during a swap is not the model the status still
    /// reports as ready.
    pub model_id: Option<String>,
    /// Number of discrete startup units completed so far (e.g. lexicon, head, ANE chunks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_units: Option<u32>,
    /// Total number of discrete startup units expected for this load.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_units: Option<u32>,
    /// Elapsed wall-clock time since the load began, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_millis: Option<u64>,
}

impl ModelLoadInFlight {
    /// A load of a model the reporter cannot name.
    #[must_use]
    pub const fn unnamed() -> Self {
        Self {
            model_id: None,
            completed_units: None,
            total_units: None,
            elapsed_millis: None,
        }
    }

    #[must_use]
    pub fn for_model(model_id: &str) -> Self {
        Self {
            model_id: Some(model_id.to_owned()),
            completed_units: None,
            total_units: None,
            elapsed_millis: None,
        }
    }

    /// Attaches discrete step progress and elapsed wall-clock time to this load report.
    #[must_use]
    pub const fn with_progress(
        mut self,
        completed_units: u32,
        total_units: u32,
        elapsed_millis: u64,
    ) -> Self {
        self.completed_units = Some(completed_units);
        self.total_units = Some(total_units);
        self.elapsed_millis = Some(elapsed_millis);
        self
    }
}

#[cfg(test)]
#[path = "model_load_in_flight_tests.rs"]
mod tests;
