//! Linux same-UID peer process attribution via `/proc` (100% safe Rust, #3319).

use std::fs;
use std::net::SocketAddr;

use super::peer_attribution::{VerifiedClientProcess, executable_basename};

/// Finds the local process owning the client loopback socket via `/proc/net/tcp{,6}`
/// and `/proc/<pid>/fd`.
pub(crate) fn resolve_loopback_peer_process(
    peer_address: SocketAddr,
    local_port: Option<u16>,
) -> Option<VerifiedClientProcess> {
    let target_inode = find_tcp_socket_inode(peer_address, local_port)?;
    let target_link = format!("socket:[{target_inode}]");
    let proc_entries = fs::read_dir("/proc").ok()?;
    for entry in proc_entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if process_has_socket_link(pid, &target_link) {
            return resolve_process_by_pid(pid);
        }
    }
    None
}

/// Resolves executable path and process name from `/proc/<pid>/exe` and `comm`.
pub(crate) fn resolve_process_by_pid(pid: u32) -> Option<VerifiedClientProcess> {
    let executable_path = fs::read_link(format!("/proc/{pid}/exe"))
        .ok()
        .map(|path| path.to_string_lossy().into_owned());
    let comm_name = fs::read_to_string(format!("/proc/{pid}/comm"))
        .ok()
        .map(|comm| comm.trim().to_owned())
        .filter(|comm| !comm.is_empty());
    if executable_path.is_none() && comm_name.is_none() {
        return None;
    }
    let fallback = comm_name.as_deref().unwrap_or("unknown");
    let executable_name = executable_path
        .as_deref()
        .map(|path| executable_basename(path, fallback))
        .unwrap_or_else(|| fallback.to_owned());
    let process_name = comm_name.unwrap_or_else(|| executable_name.clone());
    Some(VerifiedClientProcess {
        pid,
        process_name,
        executable_name,
        executable_path,
        parent_app_name: None,
    })
}

fn find_tcp_socket_inode(peer_address: SocketAddr, local_port: Option<u16>) -> Option<u64> {
    let table_path = match peer_address {
        SocketAddr::V4(_) => "/proc/net/tcp",
        SocketAddr::V6(_) => "/proc/net/tcp6",
    };
    let table_contents = fs::read_to_string(table_path).ok()?;
    let peer_port_hex = format!("{:04X}", peer_address.port());
    let local_port_hex = local_port.map(|port| format!("{port:04X}"));
    for line in table_contents.lines().skip(1) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 10 {
            continue;
        }
        let Some((_, row_local_port)) = fields[1].split_once(':') else {
            continue;
        };
        let Some((_, row_remote_port)) = fields[2].split_once(':') else {
            continue;
        };
        if !row_local_port.eq_ignore_ascii_case(&peer_port_hex) {
            continue;
        }
        if let Some(expected_remote_port) = local_port_hex.as_deref()
            && !row_remote_port.eq_ignore_ascii_case(expected_remote_port)
        {
            continue;
        }
        if let Ok(inode) = fields[9].parse::<u64>() {
            return Some(inode);
        }
    }
    None
}

fn process_has_socket_link(pid: u32, target_link: &str) -> bool {
    let Ok(fd_entries) = fs::read_dir(format!("/proc/{pid}/fd")) else {
        return false;
    };
    for fd_entry in fd_entries.flatten() {
        if let Ok(link_target) = fs::read_link(fd_entry.path())
            && link_target.to_string_lossy() == target_link
        {
            return true;
        }
    }
    false
}
