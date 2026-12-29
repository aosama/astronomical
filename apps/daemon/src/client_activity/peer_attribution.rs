//! OS-verified local peer process attribution for loopback TCP and `ipc.sock`.
//!
//! Keeps verified OS process metadata (`pid`, `process_name`, `executable_name`,
//! `executable_path`, `parent_app_name`) strictly separate from self-reported
//! HTTP `User-Agent` headers so spoofed headers cannot masquerade as a local
//! first-party app (#3319).

use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Bounded lookup budget so peer attribution can never block request serving
/// if a short-lived socket closes or the OS process table is busy.
const PEER_LOOKUP_TIMEOUT: Duration = Duration::from_millis(75);

/// Local transport over which a client reached the daemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeerTransport {
    HttpLoopback,
    UnixIpc,
}

/// Process identity verified by the operating system (same-UID `libproc`
/// socket/PID query on macOS, `/proc` on Linux, or Unix `peer_cred`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedClientProcess {
    pub pid: u32,
    pub process_name: String,
    pub executable_name: String,
    pub executable_path: Option<String>,
    pub parent_app_name: Option<String>,
}

/// Client attribution for one request, separating OS-verified process metadata
/// from self-reported HTTP `User-Agent`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientIdentity {
    pub verified: Option<VerifiedClientProcess>,
    pub user_agent: Option<String>,
    pub transport: PeerTransport,
}

#[cfg(test)]
impl ClientIdentity {
    #[must_use]
    pub fn unverified(transport: PeerTransport, user_agent: Option<String>) -> Self {
        Self {
            verified: None,
            user_agent,
            transport,
        }
    }
}

/// Extracts the macOS `.app` bundle display name from an executable path
/// inside `<AppName>.app/Contents/...`, or `None` for non-bundle binaries.
#[cfg(any(target_os = "macos", test))]
#[must_use]
pub(crate) fn extract_macos_app_bundle_name(executable_path: &str) -> Option<String> {
    let mut bundle_name: Option<String> = None;
    for component in Path::new(executable_path).components() {
        let segment = component.as_os_str().to_str()?;
        if let Some(stem) = segment.strip_suffix(".app")
            && !stem.is_empty()
        {
            // Keep the outermost `.app` (e.g. `Cursor.app` rather than a nested
            // `Cursor Helper (Plugin).app` helper inside `Contents/Frameworks`).
            if bundle_name.is_none() {
                bundle_name = Some(stem.to_owned());
            }
        }
    }
    bundle_name
}

/// Extracts the executable basename from a full path, falling back to `fallback`.
#[must_use]
pub(crate) fn executable_basename(executable_path: &str, fallback: &str) -> String {
    Path::new(executable_path)
        .file_name()
        .and_then(|file_name| file_name.to_str())
        .filter(|file_name| !file_name.is_empty())
        .unwrap_or(fallback)
        .to_owned()
}

/// Resolves the OS-verified owner of a loopback TCP peer connection without
/// blocking the Tokio reactor; returns `None` on timeout or vanished sockets.
pub(crate) async fn resolve_loopback_peer_async(
    peer_address: Option<SocketAddr>,
    local_port: Option<u16>,
) -> Option<VerifiedClientProcess> {
    let peer_address = peer_address?;
    if !peer_address.ip().is_loopback() {
        return None;
    }
    let lookup_task = tokio::task::spawn_blocking(move || {
        resolve_loopback_peer_blocking(peer_address, local_port)
    });
    match tokio::time::timeout(PEER_LOOKUP_TIMEOUT, lookup_task).await {
        Ok(Ok(resolved_process)) => resolved_process,
        Ok(Err(_)) | Err(_) => None,
    }
}

/// Resolves the OS-verified process metadata for a known Unix socket peer PID
/// without blocking the Tokio reactor.
pub(crate) async fn resolve_pid_async(peer_pid: Option<u32>) -> Option<VerifiedClientProcess> {
    let peer_pid = peer_pid?;
    let lookup_task = tokio::task::spawn_blocking(move || resolve_pid_blocking(peer_pid));
    match tokio::time::timeout(PEER_LOOKUP_TIMEOUT, lookup_task).await {
        Ok(Ok(resolved_process)) => resolved_process,
        Ok(Err(_)) | Err(_) => None,
    }
}

pub(crate) fn resolve_loopback_peer_blocking(
    peer_address: SocketAddr,
    local_port: Option<u16>,
) -> Option<VerifiedClientProcess> {
    #[cfg(target_os = "macos")]
    {
        super::macos_peer_lookup::resolve_loopback_peer_process(peer_address, local_port)
    }
    #[cfg(target_os = "linux")]
    {
        super::linux_peer_lookup::resolve_loopback_peer_process(peer_address, local_port)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (peer_address, local_port);
        None
    }
}

pub(crate) fn resolve_pid_blocking(peer_pid: u32) -> Option<VerifiedClientProcess> {
    #[cfg(target_os = "macos")]
    {
        super::macos_peer_lookup::resolve_process_by_pid(peer_pid)
    }
    #[cfg(target_os = "linux")]
    {
        super::linux_peer_lookup::resolve_process_by_pid(peer_pid)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = peer_pid;
        None
    }
}
