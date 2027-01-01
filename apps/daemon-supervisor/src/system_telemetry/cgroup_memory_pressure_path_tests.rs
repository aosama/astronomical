use std::path::{Path, PathBuf};

use super::cgroup_memory_pressure_path;

const MOUNT_ROOT: &str = "/sys/fs/cgroup";

fn pressure_path_for(cgroup_membership_text: &str) -> Option<PathBuf> {
    cgroup_memory_pressure_path(cgroup_membership_text, Path::new(MOUNT_ROOT))
}

#[test]
fn should_find_the_pressure_file_of_a_nested_group() {
    assert_eq!(
        pressure_path_for("0::/system.slice/docker-1a2b.scope\n"),
        Some(PathBuf::from(
            "/sys/fs/cgroup/system.slice/docker-1a2b.scope/memory.pressure"
        ))
    );
}

#[test]
fn should_read_the_mount_roots_own_file_for_a_namespaced_container() {
    assert_eq!(
        pressure_path_for("0::/\n"),
        Some(PathBuf::from("/sys/fs/cgroup/memory.pressure"))
    );
}

#[test]
fn should_use_the_unified_line_when_version_one_groups_are_also_listed() {
    let hybrid_membership =
        "12:memory:/user.slice\n1:name=systemd:/user.slice\n0::/user.slice/session-2.scope\n";
    assert_eq!(
        pressure_path_for(hybrid_membership),
        Some(PathBuf::from(
            "/sys/fs/cgroup/user.slice/session-2.scope/memory.pressure"
        ))
    );
}

#[test]
fn should_ignore_a_trailing_slash_on_the_group_path() {
    assert_eq!(
        pressure_path_for("0::/app/"),
        Some(PathBuf::from("/sys/fs/cgroup/app/memory.pressure"))
    );
}

#[test]
fn should_find_nothing_when_only_version_one_groups_are_listed() {
    assert_eq!(
        pressure_path_for("12:memory:/docker/1a2b\n4:cpu,cpuacct:/docker/1a2b\n"),
        None
    );
}

#[test]
fn should_find_nothing_in_empty_membership_text() {
    assert_eq!(pressure_path_for(""), None);
}

#[test]
fn should_refuse_a_group_path_that_is_not_absolute() {
    assert_eq!(pressure_path_for("0::system.slice\n"), None);
}

#[test]
fn should_refuse_a_group_path_that_climbs_out_of_the_mount() {
    assert_eq!(pressure_path_for("0::/../../etc\n"), None);
}
