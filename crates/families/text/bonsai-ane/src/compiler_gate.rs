//! Coordinates foreground Core ML specialization and background speculative
//! warmup on macOS's single serial `ANECompilerService` (issue #3538).
//!
//! Foreground request preparation (`bucket_preparation.rs`) acquires an RAII
//! [`ForegroundCompileGuard`] that pauses background warmup between Core ML
//! loads and advances `active_tier_slots` so background threads never waste
//! minutes compiling obsolete lower-tier programs ahead of a waiting user turn.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const BACKGROUND_CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(25);
/// Process-wide count of active foreground Core ML compilations across all
/// co-resident/parked bundles so background DFlash2 threads on parked models
/// automatically yield `ANECompilerService` to any foreground model load.
static PROCESS_ACTIVE_FOREGROUND_COMPILES: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
struct GateState {
    active_foreground_compiles: usize,
    active_tier_slots: usize,
}

#[derive(Debug)]
struct GateInner {
    state: Mutex<GateState>,
    condvar: Condvar,
}

/// Shared synchronization gate coordinating foreground and background Core ML
/// compilations for one loaded pure-ANE bundle.
#[derive(Clone, Debug)]
pub(crate) struct AneCompilerGate {
    inner: Arc<GateInner>,
}

/// RAII token held while a foreground request compiles cold Core ML buckets.
pub(crate) struct ForegroundCompileGuard {
    inner: Arc<GateInner>,
}

impl AneCompilerGate {
    #[must_use]
    pub(crate) fn new(initial_tier_slots: usize) -> Self {
        Self {
            inner: Arc::new(GateInner {
                state: Mutex::new(GateState {
                    active_foreground_compiles: 0,
                    active_tier_slots: initial_tier_slots,
                }),
                condvar: Condvar::new(),
            }),
        }
    }

    /// Records `tier_slots` as the active execution tier floor so background
    /// warmup skips queued per-tier buckets for superseded lower tiers.
    pub(crate) fn note_active_tier(&self, tier_slots: usize) {
        if let Ok(mut guard) = self.inner.state.lock() {
            guard.active_tier_slots = guard.active_tier_slots.max(tier_slots);
        }
    }

    /// Marks a foreground Core ML compilation active until the returned guard
    /// drops, pausing background warmup before its next `MLModel` load.
    #[must_use]
    pub(crate) fn enter_foreground_compile(
        &self,
        required_tier_slots: usize,
    ) -> ForegroundCompileGuard {
        PROCESS_ACTIVE_FOREGROUND_COMPILES.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.inner.state.lock() {
            guard.active_foreground_compiles += 1;
            guard.active_tier_slots = guard.active_tier_slots.max(required_tier_slots);
        }
        ForegroundCompileGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Blocks a background warmup worker while any foreground compilation is
    /// active in this bundle or anywhere in the worker process, returning
    /// `None` if `cancel` fires or `Some(active_tier_slots)` once clear.
    pub(crate) fn wait_for_background_turn(&self, cancel: &AtomicBool) -> Option<usize> {
        let Ok(mut guard) = self.inner.state.lock() else {
            return (!cancel.load(Ordering::Acquire)).then_some(0);
        };
        while !cancel.load(Ordering::Acquire)
            && (guard.active_foreground_compiles > 0
                || PROCESS_ACTIVE_FOREGROUND_COMPILES.load(Ordering::Acquire) > 0)
        {
            let Ok((next_guard, _)) = self
                .inner
                .condvar
                .wait_timeout(guard, BACKGROUND_CANCEL_POLL_INTERVAL)
            else {
                return None;
            };
            guard = next_guard;
        }
        (!cancel.load(Ordering::Acquire)).then_some(guard.active_tier_slots)
    }
}

impl Drop for ForegroundCompileGuard {
    fn drop(&mut self) {
        PROCESS_ACTIVE_FOREGROUND_COMPILES.fetch_sub(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.inner.state.lock() {
            guard.active_foreground_compiles = guard.active_foreground_compiles.saturating_sub(1);
            if guard.active_foreground_compiles == 0 {
                self.inner.condvar.notify_all();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_pause_background_turn_during_foreground_compile_and_advance_tier() {
        let gate = AneCompilerGate::new(8_192);
        let cancel = AtomicBool::new(false);
        assert_eq!(gate.wait_for_background_turn(&cancel), Some(8_192));

        let fg_guard = gate.enter_foreground_compile(16_384);
        let bg_gate = gate.clone();
        let handle = std::thread::spawn(move || {
            let local_cancel = AtomicBool::new(false);
            bg_gate.wait_for_background_turn(&local_cancel)
        });
        std::thread::sleep(Duration::from_millis(40));
        assert!(
            !handle.is_finished(),
            "background turn must stay paused while foreground compile guard is held"
        );
        drop(fg_guard);
        assert_eq!(handle.join().expect("bg join"), Some(16_384));

        // Negative condition: cancelled flag aborts wait immediately even under foreground lock.
        let _fg_guard2 = gate.enter_foreground_compile(32_768);
        cancel.store(true, Ordering::Release);
        assert_eq!(gate.wait_for_background_turn(&cancel), None);
    }
}
