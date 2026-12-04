//! Finds the memory pressure file of the control group the daemon runs in.
//!
//! `/proc/pressure/memory` reports the whole host. In a container with a
//! memory limit the daemon can be starved while the host is calm, so the
//! group's own `memory.pressure` file is the honest reading. Pure text and
//! path work, so it is tested on every platform even though only the Linux
//! telemetry source calls it.

use std::path::{Path, PathBuf};

/// Where Linux mounts the unified (version 2) control group hierarchy.
pub(crate) const UNIFIED_CGROUP_MOUNT_ROOT: &str = "/sys/fs/cgroup";
const UNIFIED_HIERARCHY_PREFIX: &str = "0::";
const MEMORY_PRESSURE_FILE_NAME: &str = "memory.pressure";

/// Maps the text of `/proc/self/cgroup` to the group's `memory.pressure`
/// file under `cgroup_mount_root`.
///
/// Only the unified hierarchy's `0::<path>` line counts: version 1 groups
/// have no pressure files. In a container with its own control group
/// namespace the path is `/` and the mount root is the container's group,
/// so `/` maps to the mount root's own file. Returns `None` when the
/// process is in no unified group or the line is malformed, and the caller
/// then reads the host's pressure.
pub(crate) fn cgroup_memory_pressure_path(
    cgroup_membership_text: &str,
    cgroup_mount_root: &Path,
) -> Option<PathBuf> {
    let relative_group_path = unified_group_path(cgroup_membership_text)?
        .strip_prefix('/')?
        .trim_end_matches('/');
    // The kernel writes these paths, but a `..` would still lead the join
    // out of the mount, so it is refused rather than trusted.
    for path_component in relative_group_path.split('/') {
        if path_component == ".." {
            return None;
        }
    }
    Some(
        cgroup_mount_root
            .join(relative_group_path)
            .join(MEMORY_PRESSURE_FILE_NAME),
    )
}

/// The group path from the unified hierarchy's `0::<path>` line.
fn unified_group_path(cgroup_membership_text: &str) -> Option<&str> {
    for membership_line in cgroup_membership_text.lines() {
        if let Some(group_path) = membership_line.strip_prefix(UNIFIED_HIERARCHY_PREFIX) {
            return Some(group_path.trim());
        }
    }
    None
}

#[cfg(test)]
#[path = "cgroup_memory_pressure_path_tests.rs"]
mod tests;
