//! Unified step logging and 5-second periodic progress/ETA reporter shared by
//! provisioning, verification, and release commands.

use std::time::{Duration, Instant};

use crate::time::local_timestamp;

/// Standard interval between periodic progress and ETA status lines.
pub const DEFAULT_PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

pub struct StepTimer {
    step_name: &'static str,
    started_at: Instant,
}

pub fn start_step(step_name: &'static str) -> StepTimer {
    println!("{} step={step_name} status=start", local_timestamp());
    StepTimer {
        step_name,
        started_at: Instant::now(),
    }
}

impl StepTimer {
    pub fn finish(self, step_status: &str) {
        println!(
            "{} step={} status={step_status} elapsed_seconds={}",
            local_timestamp(),
            self.step_name,
            self.started_at.elapsed().as_secs()
        );
    }
}

pub fn log_line(log_text: &str) {
    println!("{} {log_text}", local_timestamp());
}

/// Estimates remaining whole seconds given `completed_units` of `total_units`
/// after `elapsed_seconds`.
pub fn estimate_eta_seconds(completed_units: u64, total_units: u64, elapsed_seconds: u64) -> u64 {
    if completed_units == 0 || completed_units >= total_units || elapsed_seconds == 0 {
        return 0;
    }
    let remaining_units = total_units - completed_units;
    (elapsed_seconds.saturating_mul(remaining_units)) / completed_units
}

/// Periodic progress/ETA tracker emitting at most once every 5 seconds.
pub struct ProgressReporter {
    label: &'static str,
    total_units: u64,
    started_at: Instant,
    next_emit_at: Instant,
}

impl ProgressReporter {
    pub fn start(label: &'static str, total_units: u64) -> Self {
        let started_at = Instant::now();
        Self {
            label,
            total_units,
            started_at,
            next_emit_at: started_at + DEFAULT_PROGRESS_INTERVAL,
        }
    }

    /// Emits a progress line to stderr if at least 5 seconds elapsed since the
    /// previous report.
    pub fn maybe_report(&mut self, completed_units: u64) {
        let now = Instant::now();
        if now < self.next_emit_at {
            return;
        }
        self.next_emit_at = now + DEFAULT_PROGRESS_INTERVAL;
        let elapsed_seconds = now.duration_since(self.started_at).as_secs();
        let percentage = completed_units
            .saturating_mul(100)
            .checked_div(self.total_units)
            .unwrap_or(100);
        let eta_seconds = estimate_eta_seconds(completed_units, self.total_units, elapsed_seconds);
        eprintln!(
            "[{}] status=progress completed={completed_units}/{} percentage={percentage} elapsed_seconds={elapsed_seconds} eta_seconds={eta_seconds}",
            self.label, self.total_units
        );
    }
}

#[cfg(test)]
#[path = "step_log_tests.rs"]
mod tests;
