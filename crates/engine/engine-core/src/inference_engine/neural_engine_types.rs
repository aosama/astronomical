//! Shared Apple Neural Engine telemetry and idle prewarming step types
//! exchanged across the `InferenceEngine` and `MlxInferenceExecution`
//! boundaries (`#3794`, `#3799`).

use ipc_protocol::{NeuralEnginePrefillStatus, NeuralEngineVisionStatus};

/// Changed live Apple Neural Engine prefill and vision statuses polled during
/// active prompt processing (`#3794`).
pub type LiveNeuralEngineTelemetryUpdate = (
    Option<NeuralEnginePrefillStatus>,
    Option<NeuralEngineVisionStatus>,
);

/// Progress step returned when advancing non-blocking idle Apple Neural Engine
/// vision bucket prewarming between requests (`#3799`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NeuralEngineVisionPrewarmStep {
    /// Every effective vision bucket is loaded (or prewarming is suppressed,
    /// unavailable, or not applicable); the worker stops waking after emitting
    /// any final `status_update`.
    Complete {
        status_update: Option<NeuralEngineVisionStatus>,
    },
    /// Background compilation or bucket loading is still in progress; the
    /// worker keeps polling on its idle cadence and emits `status_update` when
    /// `Some`.
    InProgress {
        status_update: Option<NeuralEngineVisionStatus>,
    },
}

impl NeuralEngineVisionPrewarmStep {
    /// Completed step with no status change to emit.
    pub const DONE: Self = Self::Complete {
        status_update: None,
    };
}
