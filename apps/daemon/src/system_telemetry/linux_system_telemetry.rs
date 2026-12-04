//! Linux system telemetry: memory pressure from the kernel's pressure stall
//! information. Linux builds run MLX on the CPU, so there is no GPU to
//! sample and GPU utilization reads as unavailable.

use std::path::Path;

use super::SystemTelemetrySource;
use super::cgroup_memory_pressure_path::{UNIFIED_CGROUP_MOUNT_ROOT, cgroup_memory_pressure_path};
use super::memory_pressure_levels::parse_linux_memory_pressure_level;

const HOST_PRESSURE_STALL_MEMORY_PATH: &str = "/proc/pressure/memory";
const CGROUP_MEMBERSHIP_PATH: &str = "/proc/self/cgroup";

/// The Linux telemetry source.
pub(crate) struct LinuxSystemTelemetry;

impl SystemTelemetrySource for LinuxSystemTelemetry {
    fn sample_gpu_utilization_percentage() -> Option<f64> {
        None
    }

    async fn sample_memory_pressure_level() -> Option<&'static str> {
        let pressure_stall_text = match read_cgroup_pressure_stall_text().await {
            Some(cgroup_pressure_stall_text) => cgroup_pressure_stall_text,
            None => read_host_pressure_stall_text().await?,
        };
        parse_linux_memory_pressure_level(&pressure_stall_text)
    }
}

/// The daemon's own control group's pressure, which is what a memory limit
/// on a container starves; `None` outside a unified control group or where
/// the group has no readable pressure file.
async fn read_cgroup_pressure_stall_text() -> Option<String> {
    let cgroup_membership_text = tokio::fs::read_to_string(CGROUP_MEMBERSHIP_PATH)
        .await
        .ok()?;
    let group_pressure_path = cgroup_memory_pressure_path(
        &cgroup_membership_text,
        Path::new(UNIFIED_CGROUP_MOUNT_ROOT),
    )?;
    match tokio::fs::read_to_string(&group_pressure_path).await {
        Ok(group_pressure_stall_text) => Some(group_pressure_stall_text),
        Err(group_pressure_read_error) => {
            tracing::debug!(
                %group_pressure_read_error,
                path = %group_pressure_path.display(),
                "control group memory pressure unreadable; reading the host's"
            );
            None
        }
    }
}

async fn read_host_pressure_stall_text() -> Option<String> {
    match tokio::fs::read_to_string(HOST_PRESSURE_STALL_MEMORY_PATH).await {
        Ok(host_pressure_stall_text) => Some(host_pressure_stall_text),
        Err(pressure_read_error) => {
            tracing::debug!(%pressure_read_error, "Linux memory pressure probe failed");
            None
        }
    }
}
