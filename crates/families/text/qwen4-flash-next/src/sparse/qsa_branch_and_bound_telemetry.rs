//! Zero-wait atomic telemetry for QSA convex branch-and-bound super-block
//! selection (#3592).
//!
//! Records how often the branch-and-bound path was attempted, how often it
//! served, and why it yielded to flat scoring (`disabled`, `below_crossover`,
//! or `unsupported_shape`) without synchronizing or waiting on the GPU stream.

use std::sync::atomic::{AtomicU64, Ordering};

/// Point-in-time snapshot of [`QsaBranchAndBoundTelemetry`] counters.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct QsaBranchAndBoundTelemetrySnapshot {
    pub attempted_calls: u64,
    pub served_calls: u64,
    pub disabled_skips: u64,
    pub below_crossover_skips: u64,
    pub unsupported_shape_fallbacks: u64,
    pub evaluated_superblocks_total: u64,
}

/// Shared enablement flag and lock-free telemetry counters for QSA branch-and-bound
/// kernel families (`Q <= 8` decode/verify and `Q > 8` dual-ball prefill).
#[derive(Debug, Default)]
pub struct QsaBranchAndBoundGate {
    enabled: bool,
    telemetry: QsaBranchAndBoundTelemetry,
}

impl QsaBranchAndBoundGate {
    #[must_use]
    pub fn telemetry_snapshot(&self) -> QsaBranchAndBoundTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub fn reset_telemetry(&self) {
        self.telemetry.reset();
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn check_above_crossover(&self, block_count: i32, min_complete_blocks: i32) -> bool {
        self.telemetry
            .check_above_crossover(block_count, min_complete_blocks)
    }

    pub(super) fn run_enabled<T, E>(
        &self,
        block_count: i32,
        superblock_blocks: i32,
        runner: impl FnOnce() -> Result<Option<T>, E>,
    ) -> Result<Option<T>, E> {
        self.telemetry
            .run_enabled_selection(self.enabled, block_count, superblock_blocks, runner)
    }
}

macro_rules! impl_qsa_bnb_gate_deref {
    ($kernel_type:ty) => {
        impl std::ops::Deref for $kernel_type {
            type Target = super::qsa_branch_and_bound_telemetry::QsaBranchAndBoundGate;

            fn deref(&self) -> &Self::Target {
                &self.gate
            }
        }

        impl std::ops::DerefMut for $kernel_type {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.gate
            }
        }
    };
}
pub(super) use impl_qsa_bnb_gate_deref;

/// Lock-free atomic tallies owned by [`QsaBranchAndBoundGate`].
#[derive(Debug, Default)]
pub struct QsaBranchAndBoundTelemetry {
    attempted_calls: AtomicU64,
    served_calls: AtomicU64,
    disabled_skips: AtomicU64,
    below_crossover_skips: AtomicU64,
    unsupported_shape_fallbacks: AtomicU64,
    evaluated_superblocks_total: AtomicU64,
}

impl QsaBranchAndBoundTelemetry {
    pub fn record_attempt(&self) {
        self.attempted_calls.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_disabled_skip(&self) {
        self.disabled_skips.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_below_crossover_skip(&self) {
        self.below_crossover_skips.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_unsupported_shape_fallback(&self) {
        self.unsupported_shape_fallbacks
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_served(&self, evaluated_superblocks: u64) {
        self.served_calls.fetch_add(1, Ordering::Relaxed);
        self.evaluated_superblocks_total
            .fetch_add(evaluated_superblocks, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> QsaBranchAndBoundTelemetrySnapshot {
        QsaBranchAndBoundTelemetrySnapshot {
            attempted_calls: self.attempted_calls.load(Ordering::Relaxed),
            served_calls: self.served_calls.load(Ordering::Relaxed),
            disabled_skips: self.disabled_skips.load(Ordering::Relaxed),
            below_crossover_skips: self.below_crossover_skips.load(Ordering::Relaxed),
            unsupported_shape_fallbacks: self.unsupported_shape_fallbacks.load(Ordering::Relaxed),
            evaluated_superblocks_total: self.evaluated_superblocks_total.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.attempted_calls.store(0, Ordering::Relaxed);
        self.served_calls.store(0, Ordering::Relaxed);
        self.disabled_skips.store(0, Ordering::Relaxed);
        self.below_crossover_skips.store(0, Ordering::Relaxed);
        self.unsupported_shape_fallbacks.store(0, Ordering::Relaxed);
        self.evaluated_superblocks_total.store(0, Ordering::Relaxed);
    }

    /// Returns `true` when `block_count > min_complete_blocks`, or records an
    /// attempt plus a below-crossover skip and returns `false`.
    pub(super) fn check_above_crossover(&self, block_count: i32, min_complete_blocks: i32) -> bool {
        if block_count <= min_complete_blocks {
            self.record_attempt();
            self.record_below_crossover_skip();
            return false;
        }
        true
    }

    /// Wraps a branch-and-bound selection runner with uniform attempt, disabled,
    /// served-superblock, and unsupported-shape telemetry accounting.
    pub(super) fn run_enabled_selection<T, E>(
        &self,
        enabled: bool,
        block_count: i32,
        superblock_blocks: i32,
        runner: impl FnOnce() -> Result<Option<T>, E>,
    ) -> Result<Option<T>, E> {
        self.record_attempt();
        if !enabled {
            self.record_disabled_skip();
            return Ok(None);
        }
        match runner()? {
            Some(selected) => {
                let total_sbs = (block_count + superblock_blocks - 1) / superblock_blocks;
                self.record_served(total_sbs.max(0) as u64);
                Ok(Some(selected))
            }
            None => {
                self.record_unsupported_shape_fallback();
                Ok(None)
            }
        }
    }
}
