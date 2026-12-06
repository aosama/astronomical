//! Which model is loading, reported while the status alone cannot say.

use serde::{Deserialize, Serialize};

/// What kind of preparation work a model load or lazy bucket compilation is
/// performing, so status surfaces say what is actually happening instead of a
/// generic "Loading".
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelLoadStage {
    /// Core ML is compiling or specializing `.mlmodelc` programs for the Apple
    /// Neural Engine (either on initial load or when compiling lazy prompt or
    /// vision buckets on first use).
    CompilingNeuralEngine,
}

/// Sent when a load starts, updated as discrete load stages finish, and cleared
/// when readiness or failure ends the load.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelLoadInFlight {
    /// The model being loaded, which during a swap is not the model the status still
    /// reports as ready.
    pub model_id: Option<String>,
    /// Optional stage describing the active preparation work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<ModelLoadStage>,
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
            stage: None,
            completed_units: None,
            total_units: None,
            elapsed_millis: None,
        }
    }

    #[must_use]
    pub fn for_model(model_id: &str) -> Self {
        Self {
            model_id: Some(model_id.to_owned()),
            stage: None,
            completed_units: None,
            total_units: None,
            elapsed_millis: None,
        }
    }

    /// Attaches a descriptive stage to this load report.
    #[must_use]
    pub const fn with_stage(mut self, stage: ModelLoadStage) -> Self {
        self.stage = Some(stage);
        self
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
