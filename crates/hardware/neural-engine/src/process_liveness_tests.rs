use std::process::Command;

use rustix::io::Errno;

use super::{is_alive_from_kill_probe_result, is_process_alive};

fn exited_child_process_id() -> u32 {
    let mut exited_child = Command::new("/usr/bin/true")
        .spawn()
        .expect("child process should spawn");
    let child_process_id = exited_child.id();
    exited_child.wait().expect("child process should be reaped");
    child_process_id
}

#[test]
fn should_report_current_process_alive_and_reaped_child_not_alive() {
    assert!(is_process_alive(std::process::id()));
    assert!(!is_process_alive(exited_child_process_id()));
}

#[test]
fn should_reject_zero_and_out_of_range_process_ids_without_probing_process_groups() {
    assert!(!is_process_alive(0));
    assert!(!is_process_alive(u32::MAX));
    assert!(!is_process_alive((i32::MAX as u32) + 1));
}

#[test]
fn should_treat_eperm_and_unexpected_errnos_as_alive_and_esrch_as_stopped() {
    assert!(is_alive_from_kill_probe_result(Ok(())));
    assert!(is_alive_from_kill_probe_result(Err(Errno::PERM)));
    assert!(is_alive_from_kill_probe_result(Err(Errno::INVAL)));
    assert!(!is_alive_from_kill_probe_result(Err(Errno::SRCH)));
}
