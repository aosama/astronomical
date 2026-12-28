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

/// Lock-free atomic tallies owned by [`super::sparse_attention_branch_and_bound::QsaBranchAndBoundKernels`].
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
}
