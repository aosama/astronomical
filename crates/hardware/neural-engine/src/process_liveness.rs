//! In-process POSIX process-liveness checks for Neural Engine scratch-package hygiene.
//!
//! Spawning `/bin/kill -0` forked an external process for every temporary Core ML
//! package directory inspected at worker startup. Calling the null-signal POSIX
//! check directly in-process via `rustix::process::test_kill_process` avoids
//! subprocess overhead, rejects non-positive PIDs before reaching the kernel
//! (preventing accidental process-group probes on PID 0), and treats `EPERM`
//! as alive so another user's live process never loses its scratch directory.

use rustix::io::Errno;
use rustix::process::{Pid, test_kill_process};

/// Returns `true` when `process_id` names a positive POSIX PID that currently
/// exists on this host (including processes owned by another UID that report
/// `EPERM`), and `false` when the PID is non-positive, out of range, or reports
/// `ESRCH`.
#[must_use]
pub fn is_process_alive(process_id: u32) -> bool {
    let Ok(raw_process_id) = i32::try_from(process_id) else {
        return false;
    };
    let Some(target_pid) = Pid::from_raw(raw_process_id) else {
        return false;
    };
    is_alive_from_kill_probe_result(test_kill_process(target_pid))
}

pub(crate) fn is_alive_from_kill_probe_result(probe_result: rustix::io::Result<()>) -> bool {
    match probe_result {
        Ok(()) | Err(Errno::PERM) => true,
        Err(Errno::SRCH) => false,
        // Conservative fail-safe: if the kernel returned an unexpected status,
        // treat the owner as alive so callers keep its temporary package intact.
        Err(_) => true,
    }
}

#[cfg(test)]
#[path = "process_liveness_tests.rs"]
mod process_liveness_tests;
