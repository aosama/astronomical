//! Progress-aware deadline budget for worker startup and model swaps.
//!
//! A hung load with no progress must still fail after the base load timeout
//! (60 seconds on macOS), while a cold Apple Neural Engine compilation that is
//! actively reporting `ModelLoadStage::CompilingNeuralEngine` or advancing
//! discrete load units gets enough wall-clock room to finish without tripping
//! false timeout kills on slower Macs.

use std::time::Duration;

use ipc_protocol::{ModelLoadInFlight, ModelLoadStage};
use tokio::time::Instant;

/// Hard upper bound on any single model load expressed as a multiple of the
/// base load timeout (5 × 60s = 5 minutes on macOS; proportional in fast unit
/// tests). Prevents an endlessly trickling load from wedging the worker loop.
pub(in crate::worker) const MAXIMUM_MODEL_LOAD_MULTIPLIER: u32 = 5;

/// Per-step stall tolerance while `ModelLoadStage::CompilingNeuralEngine` is
/// active (3 × 60s = 3 minutes on macOS). Core ML's synchronous specialization
/// of a single `.mlmodelc` program on older Apple Silicon can take well over
/// 60 seconds with no intermediate callback.
pub(in crate::worker) const NEURAL_ENGINE_COMPILE_STALL_MULTIPLIER: u32 = 3;

/// Tracks both the progress-driven stall deadline and the hard wall-clock cap
/// for one in-flight worker startup or model swap.
#[derive(Clone, Copy, Debug)]
pub(in crate::worker) struct ModelLoadBudget {
    started_at: Instant,
    base_timeout: Duration,
    stall_deadline: Instant,
    hard_deadline: Instant,
    saw_neural_engine_compile_stage: bool,
    highest_completed_units: Option<u32>,
}

impl ModelLoadBudget {
    /// Starts a fresh budget at `started_at` with an initial stall deadline at
    /// `started_at + base_timeout` and a hard cap at `MAXIMUM_MODEL_LOAD_MULTIPLIER`
    /// times `base_timeout`.
    #[must_use]
    pub(in crate::worker) fn start(started_at: Instant, base_timeout: Duration) -> Self {
        let stall_deadline = add_duration_clamped(started_at, base_timeout);
        let hard_cap_duration = base_timeout.saturating_mul(MAXIMUM_MODEL_LOAD_MULTIPLIER);
        let hard_deadline = add_duration_clamped(started_at, hard_cap_duration).max(stall_deadline);
        Self {
            started_at,
            base_timeout,
            stall_deadline,
            hard_deadline,
            saw_neural_engine_compile_stage: false,
            highest_completed_units: None,
        }
    }

    /// Extends the stall deadline when `model_load_in_flight` proves real
    /// forward progress: entering `CompilingNeuralEngine` or advancing
    /// `completed_units`. Repeated or metadata-only announcements do not move
    /// the deadline, and the deadline never passes `hard_deadline`.
    pub(in crate::worker) fn observe_model_load_in_flight(
        &mut self,
        observed_at: Instant,
        model_load_in_flight: &ModelLoadInFlight,
    ) {
        let is_neural_engine_compile =
            model_load_in_flight.stage == Some(ModelLoadStage::CompilingNeuralEngine);
        let entered_neural_engine_compile =
            is_neural_engine_compile && !self.saw_neural_engine_compile_stage;
        let completed_units_advanced =
            self.record_completed_units(model_load_in_flight.completed_units);
        self.saw_neural_engine_compile_stage |= is_neural_engine_compile;

        let extension_window = if entered_neural_engine_compile
            || (completed_units_advanced && is_neural_engine_compile)
        {
            self.base_timeout
                .saturating_mul(NEURAL_ENGINE_COMPILE_STALL_MULTIPLIER)
        } else if completed_units_advanced {
            self.base_timeout
        } else {
            return;
        };

        let extended_deadline =
            add_duration_clamped(observed_at, extension_window).min(self.hard_deadline);
        if extended_deadline > self.stall_deadline {
            self.stall_deadline = extended_deadline;
        }
    }

    /// Next instant at which the load must time out if no further progress
    /// arrives.
    #[must_use]
    pub(in crate::worker) fn next_deadline(&self) -> Instant {
        self.stall_deadline.min(self.hard_deadline)
    }

    /// Effective timeout window from `started_at` to the current deadline, in
    /// milliseconds, for timeout diagnostics.
    #[must_use]
    pub(in crate::worker) fn effective_timeout_millis(&self) -> u128 {
        self.next_deadline()
            .saturating_duration_since(self.started_at)
            .as_millis()
    }

    fn record_completed_units(&mut self, reported_completed_units: Option<u32>) -> bool {
        let Some(reported_units) = reported_completed_units else {
            return false;
        };
        match self.highest_completed_units {
            None => {
                self.highest_completed_units = Some(reported_units);
                reported_units > 0
            }
            Some(previous_units) if reported_units > previous_units => {
                self.highest_completed_units = Some(reported_units);
                true
            }
            Some(_) => false,
        }
    }
}

/// Upper bound on any single duration added to an `Instant` (365 days) so
/// pathological durations clamp forward instead of overflowing and wrapping
/// backwards to `origin`.
const MAXIMUM_CLAMPED_DURATION: Duration = Duration::from_secs(365 * 24 * 60 * 60);

fn add_duration_clamped(origin: Instant, duration: Duration) -> Instant {
    let bounded_duration = duration.min(MAXIMUM_CLAMPED_DURATION);
    origin.checked_add(bounded_duration).unwrap_or(origin)
}

#[cfg(test)]
#[path = "load_deadline_tests.rs"]
mod load_deadline_tests;
