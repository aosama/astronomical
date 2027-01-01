//! Unit tests for the worker exit descriptions the daemon logs on a death.

use std::os::unix::process::ExitStatusExt;
use std::process::ExitStatus;

use super::{CRASH_RECORD_LOCATION, worker_exit_cause_label, worker_exit_status_description};

/// A wait status for a process that exited normally: the code sits in the
/// second byte, as `waitpid` reports it.
fn exited_with_code(exit_code: i32) -> ExitStatus {
    ExitStatus::from_raw(exit_code << 8)
}

/// A wait status for a process a signal ended: the signal is the low byte.
fn killed_by_signal(signal_number: i32) -> ExitStatus {
    ExitStatus::from_raw(signal_number)
}

#[test]
fn should_describe_fault_signals_sigkill_non_fault_signals_and_exit_code_boundaries() {
    for (signal_number, signal_name) in [
        (libc::SIGILL, "SIGILL"),
        (libc::SIGTRAP, "SIGTRAP"),
        (libc::SIGABRT, "SIGABRT"),
        (libc::SIGFPE, "SIGFPE"),
        (libc::SIGBUS, "SIGBUS"),
        (libc::SIGSEGV, "SIGSEGV"),
    ] {
        let description = worker_exit_status_description(killed_by_signal(signal_number));
        assert!(description.contains(signal_name), "{description}");
        assert!(description.contains(CRASH_RECORD_LOCATION), "{description}");
    }

    let sigkill_description = worker_exit_status_description(killed_by_signal(9));
    assert!(sigkill_description.starts_with("terminated by signal 9 (SIGKILL)"));
    assert!(sigkill_description.contains("no crash record exists"));

    assert_eq!(
        worker_exit_status_description(killed_by_signal(15)),
        "terminated by signal 15 (SIGTERM)"
    );
    assert_eq!(
        worker_exit_status_description(killed_by_signal(30)),
        "terminated by signal 30"
    );

    // SIGUSR1 is 10 on Linux, the number macOS gives SIGBUS.
    let sigusr1_description = worker_exit_status_description(killed_by_signal(libc::SIGUSR1));
    assert_eq!(
        sigusr1_description,
        format!("terminated by signal {}", libc::SIGUSR1)
    );
    assert!(!sigusr1_description.contains(CRASH_RECORD_LOCATION));

    assert_eq!(
        worker_exit_status_description(exited_with_code(0)),
        "exit code 0"
    );
    assert_eq!(
        worker_exit_status_description(exited_with_code(255)),
        "exit code 255"
    );
}

#[test]
fn should_format_exit_cause_labels_for_problem_reports_and_omit_requested_exits() {
    assert_eq!(
        worker_exit_cause_label(ExitStatus::from_raw(6)).as_deref(),
        Some("signal 6 (SIGABRT)")
    );
    assert_eq!(
        worker_exit_cause_label(ExitStatus::from_raw(9)).as_deref(),
        Some("signal 9 (SIGKILL, killed from outside)")
    );
    assert_eq!(
        worker_exit_cause_label(ExitStatus::from_raw(101 << 8)).as_deref(),
        Some("exit code 101")
    );
    assert_eq!(
        worker_exit_cause_label(ExitStatus::from_raw(31)).as_deref(),
        Some("signal 31")
    );
    assert_eq!(worker_exit_cause_label(ExitStatus::from_raw(0)), None);
    assert_eq!(worker_exit_cause_label(ExitStatus::from_raw(15)), None);
}

#[test]
fn should_keep_platform_specific_crash_record_wording_and_signal_numbers() {
    #[cfg(target_os = "linux")]
    {
        // The kernel keeps 15 characters of a process name, and systemd-coredump
        // files the core under that, so the full binary name finds nothing.
        let worker_process_name: String =
            "astronomical-inference-worker".chars().take(15).collect();
        let description = worker_exit_status_description(killed_by_signal(libc::SIGSEGV));
        assert!(
            description.contains(&format!("coredumpctl list {worker_process_name}`")),
            "{description}"
        );
    }

    #[cfg(target_os = "macos")]
    {
        // Pinned as literals so macOS log lines stay stable when Linux wording evolves.
        assert_eq!(
            worker_exit_status_description(killed_by_signal(10)),
            "terminated by signal 10 (SIGBUS); the faulting stack is in the \
             astronomical-inference-worker crash report under ~/Library/Logs/DiagnosticReports"
        );
        assert_eq!(
            worker_exit_status_description(killed_by_signal(9)),
            "terminated by signal 9 (SIGKILL); killed from outside the process (jetsam memory \
             pressure, the GPU watchdog, or the daemon), so no crash record exists"
        );
        assert_eq!(
            worker_exit_status_description(killed_by_signal(15)),
            "terminated by signal 15 (SIGTERM)"
        );
        for (signal_number, signal_name) in [
            (4, "SIGILL"),
            (5, "SIGTRAP"),
            (6, "SIGABRT"),
            (8, "SIGFPE"),
            (11, "SIGSEGV"),
        ] {
            assert!(
                worker_exit_status_description(killed_by_signal(signal_number)).starts_with(
                    &format!(
                        "terminated by signal {signal_number} ({signal_name}); the faulting stack"
                    )
                )
            );
        }
    }
}
