//! Opt-out, macOS VM-pressure-aware AGX clock and command-queue keep-alive policy.
//!
//! Between replies, Apple Silicon AGX clocks ramp down after a few seconds of
//! silence. A brief, bounded keep-alive cadence (750 ms for up to 120 s after
//! a completed reply) keeps interactive multi-turn GPU latency warm while
//! halting immediately whenever macOS reports `Warning` or `Critical` VM
//! pressure, when the 120 s window expires, when no autoregressive model is
//! loaded, or when explicitly disabled via configuration.

use std::sync::Arc;
use std::time::Duration;

use engine_core::memory::{VmPressureLevel, read_system_vm_pressure_level};
use tokio::time::Instant;

/// Default bounded window after the last reply during which residency pulses
/// may fire.
pub const DEFAULT_AGX_KEEP_ALIVE_WINDOW: Duration = Duration::from_secs(120);

/// Default cadence between residency pulses inside the active window.
pub const DEFAULT_AGX_KEEP_ALIVE_PULSE_INTERVAL: Duration = Duration::from_millis(750);

/// Explicit configuration for the idle AGX keep-alive policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AgxResidencyKeepAliveConfig {
    pub is_enabled: bool,
    pub active_window: Duration,
    pub pulse_interval: Duration,
}

impl Default for AgxResidencyKeepAliveConfig {
    fn default() -> Self {
        Self {
            is_enabled: true,
            active_window: DEFAULT_AGX_KEEP_ALIVE_WINDOW,
            pulse_interval: DEFAULT_AGX_KEEP_ALIVE_PULSE_INTERVAL,
        }
    }
}

impl AgxResidencyKeepAliveConfig {
    /// Explicitly disables idle AGX keep-alive pulses.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn disabled() -> Self {
        Self {
            is_enabled: false,
            active_window: DEFAULT_AGX_KEEP_ALIVE_WINDOW,
            pulse_interval: DEFAULT_AGX_KEEP_ALIVE_PULSE_INTERVAL,
        }
    }
}

/// Decision for the worker's idle wait loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeepAliveWaitPlan {
    /// Wait up to this duration, then re-check pressure and pulse if still safe.
    PulseAfter(Duration),
    /// Do not arm a keep-alive timer; let the idle worker sleep without waking.
    Stop,
}

type PressureReader = Arc<dyn Fn() -> VmPressureLevel + Send + Sync>;

/// Per-worker keep-alive state machine with an injectable VM-pressure sampler.
pub(crate) struct AgxResidencyKeepAliveState {
    config: AgxResidencyKeepAliveConfig,
    window_started_at: Option<Instant>,
    has_halted_for_pressure: bool,
    pressure_reader: PressureReader,
}

impl Default for AgxResidencyKeepAliveState {
    fn default() -> Self {
        Self::new(AgxResidencyKeepAliveConfig::default())
    }
}

impl AgxResidencyKeepAliveState {
    pub(crate) fn new(config: AgxResidencyKeepAliveConfig) -> Self {
        Self {
            config,
            window_started_at: None,
            has_halted_for_pressure: false,
            pressure_reader: Arc::new(read_system_vm_pressure_level),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_config(&mut self, config: AgxResidencyKeepAliveConfig) {
        self.config = config;
        if !config.is_enabled {
            self.window_started_at = None;
        }
    }

    #[cfg(test)]
    pub(crate) fn with_pressure_reader(
        mut self,
        pressure_reader: impl Fn() -> VmPressureLevel + Send + Sync + 'static,
    ) -> Self {
        self.pressure_reader = Arc::new(pressure_reader);
        self
    }

    /// Arms or refreshes the bounded idle keep-alive window after a reply runs.
    pub(crate) fn record_activity(&mut self, now: Instant) {
        if !self.config.is_enabled {
            self.window_started_at = None;
            return;
        }
        self.window_started_at = Some(now);
        self.has_halted_for_pressure = false;
    }

    /// Disarms the keep-alive window (for example after unloading a model).
    pub(crate) fn clear(&mut self) {
        self.window_started_at = None;
        self.has_halted_for_pressure = false;
    }

    /// Computes whether the idle wait loop should arm a keep-alive timer.
    pub(crate) fn plan_next_wait(
        &mut self,
        now: Instant,
        has_loaded_autoregressive_model: bool,
    ) -> KeepAliveWaitPlan {
        let pressure = (self.pressure_reader)();
        self.plan_next_wait_with_pressure(now, has_loaded_autoregressive_model, pressure)
    }

    /// Re-checks window and VM pressure right when the timer fires.
    pub(crate) fn should_emit_pulse_now(
        &mut self,
        now: Instant,
        has_loaded_autoregressive_model: bool,
    ) -> bool {
        let pressure = (self.pressure_reader)();
        matches!(
            self.plan_next_wait_with_pressure(now, has_loaded_autoregressive_model, pressure),
            KeepAliveWaitPlan::PulseAfter(_)
        )
    }

    fn plan_next_wait_with_pressure(
        &mut self,
        now: Instant,
        has_loaded_autoregressive_model: bool,
        pressure: VmPressureLevel,
    ) -> KeepAliveWaitPlan {
        if !self.config.is_enabled
            || !has_loaded_autoregressive_model
            || self.config.active_window.is_zero()
            || self.config.pulse_interval.is_zero()
        {
            self.window_started_at = None;
            return KeepAliveWaitPlan::Stop;
        }
        let Some(window_started_at) = self.window_started_at else {
            return KeepAliveWaitPlan::Stop;
        };
        let elapsed = now.saturating_duration_since(window_started_at);
        if elapsed >= self.config.active_window {
            self.window_started_at = None;
            return KeepAliveWaitPlan::Stop;
        }
        if pressure != VmPressureLevel::Normal {
            // Halt immediately on Warning or Critical pressure so the worker
            // stops waking and yields memory pages back to macOS.
            self.has_halted_for_pressure = true;
            self.window_started_at = None;
            return KeepAliveWaitPlan::Stop;
        }
        let remaining = self.config.active_window.saturating_sub(elapsed);
        KeepAliveWaitPlan::PulseAfter(self.config.pulse_interval.min(remaining))
    }

    #[cfg(test)]
    pub(crate) const fn has_halted_for_pressure(&self) -> bool {
        self.has_halted_for_pressure
    }
}

#[cfg(test)]
#[path = "agx_residency_keep_alive_tests.rs"]
mod agx_residency_keep_alive_tests;
