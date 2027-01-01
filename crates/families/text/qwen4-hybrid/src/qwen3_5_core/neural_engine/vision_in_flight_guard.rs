//! RAII exclusion guard pausing Apple Neural Engine text-prefill slices while
//! a background ANE vision encode is in flight (issue #3689).
//!
//! Sharing one `Arc<AtomicUsize>` across `QwenNeuralEngineVisionTower` and
//! every attached text-prefill ANE engine (`Shared Expert`, `in_proj_z`,
//! `Attention-IN`, `Mixer OUT`) prevents `aned` contention during multi-image
//! ANE-vision <-> GPU-prefill pipelining while guaranteeing zero latch leaks
//! on completion, error, cancellation, or unwind.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Increments a shared counter on acquisition and decrements it on drop.
///
/// Holders MUST declare any background worker completion handle BEFORE this
/// guard so Rust drops and drains the in-flight worker before this guard
/// releases text-prefill ANE slices.
#[derive(Debug)]
pub struct VisionInFlightPauseGuard {
    in_flight_count: Arc<AtomicUsize>,
}

impl VisionInFlightPauseGuard {
    /// Increments `in_flight_count` and returns a guard that decrements it
    /// when dropped.
    #[must_use]
    pub fn acquire(in_flight_count: Arc<AtomicUsize>) -> Self {
        in_flight_count.fetch_add(1, Ordering::AcqRel);
        Self { in_flight_count }
    }
}

impl Drop for VisionInFlightPauseGuard {
    fn drop(&mut self) {
        self.in_flight_count.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::VisionInFlightPauseGuard;

    #[test]
    fn should_increment_on_acquire_and_decrement_on_drop_and_unwind() {
        let counter = Arc::new(AtomicUsize::new(0));
        assert_eq!(counter.load(Ordering::Acquire), 0);

        let outer_guard = VisionInFlightPauseGuard::acquire(Arc::clone(&counter));
        assert_eq!(counter.load(Ordering::Acquire), 1);

        {
            let inner_guard = VisionInFlightPauseGuard::acquire(Arc::clone(&counter));
            assert_eq!(counter.load(Ordering::Acquire), 2);
            drop(inner_guard);
        }
        assert_eq!(counter.load(Ordering::Acquire), 1);

        let unwind_counter = Arc::clone(&counter);
        let unwind_outcome = std::panic::catch_unwind(move || {
            let _panicking_guard = VisionInFlightPauseGuard::acquire(unwind_counter);
            panic!("simulated failure while vision is in flight");
        });
        assert!(unwind_outcome.is_err());
        assert_eq!(counter.load(Ordering::Acquire), 1);

        drop(outer_guard);
        assert_eq!(counter.load(Ordering::Acquire), 0);
    }
}
