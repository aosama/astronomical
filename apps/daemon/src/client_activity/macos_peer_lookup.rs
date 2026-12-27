#![allow(unsafe_code)]
//! macOS same-UID peer process attribution via public `libproc` APIs (#3319).
//!
//! Uses `proc_listpids(PROC_UID_ONLY)`, `proc_pidinfo(PROC_PIDLISTFDS)`,
//! `proc_pidfdinfo(PROC_PIDFDSOCKETINFO)`, `proc_pidpath`, and
//! `proc_pidinfo(PROC_PIDTBSDINFO)` — all public, unprivileged same-UID APIs.

use std::ffi::CStr;
use std::mem::{size_of, zeroed};
use std::net::SocketAddr;

use super::peer_attribution::{
    VerifiedClientProcess, executable_basename, extract_macos_app_bundle_name,
};

// Public Darwin `libproc.h` / `sys/proc_info.h` ABI constants (verified against
// the macOS SDK headers; `libc` 0.2 does not currently re-export these four).
const PROC_UID_ONLY: u32 = 4;
const PROC_PIDFDSOCKETINFO: libc::c_int = 3;
const SOCKINFO_TCP: i32 = 2;
const SOCKET_FDINFO_BYTES: usize = 792;
const OFFSET_SOI_FAMILY: usize = 184;
const OFFSET_SOI_KIND: usize = 256;
const OFFSET_INSI_FPORT: usize = 264;
const OFFSET_INSI_LPORT: usize = 268;
const PROC_PIDPATH_MAX_BYTES: usize = 4096;
const MAX_ANCESTOR_WALK_DEPTH: usize = 8;

#[repr(C, align(8))]
struct AlignedSocketFdInfoBuffer([u8; SOCKET_FDINFO_BYTES]);

/// Finds the same-UID process owning the client TCP socket matching
/// `peer_address.port()` (and `local_port` when known).
pub(crate) fn resolve_loopback_peer_process(
    peer_address: SocketAddr,
    local_port: Option<u16>,
) -> Option<VerifiedClientProcess> {
    let target_peer_port = peer_address.port();
    let candidate_pids = list_same_uid_pids();
    for raw_pid in candidate_pids {
        if raw_pid <= 0 {
            continue;
        }
        if process_owns_tcp_socket(raw_pid, target_peer_port, local_port)
            && let Some(process) = resolve_process_by_pid(raw_pid as u32)
        {
            return Some(process);
        }
    }
    None
}

/// Resolves executable path, process name, and hosting `.app` bundle name for `pid`.
pub(crate) fn resolve_process_by_pid(pid: u32) -> Option<VerifiedClientProcess> {
    let raw_pid = i32::try_from(pid).ok()?;
    let bsd_info = read_proc_bsdinfo(raw_pid);
    let executable_path = read_proc_pidpath(raw_pid);
    if bsd_info.is_none() && executable_path.is_none() {
        return None;
    }
    let bsd_name = bsd_info.as_ref().and_then(bsdinfo_process_name);
    let fallback_name = bsd_name.as_deref().unwrap_or("unknown");
    let executable_name = executable_path
        .as_deref()
        .map(|path| executable_basename(path, fallback_name))
        .unwrap_or_else(|| fallback_name.to_owned());
    let process_name = bsd_name.unwrap_or_else(|| executable_name.clone());
    let parent_app_name = resolve_hosting_app_name(
        executable_path.as_deref(),
        bsd_info.map(|info| info.pbi_ppid),
    );
    Some(VerifiedClientProcess {
        pid,
        process_name,
        executable_name,
        executable_path,
        parent_app_name,
    })
}

fn list_same_uid_pids() -> Vec<libc::pid_t> {
    // SAFETY: `getuid()` has no preconditions and returns the current process UID.
    let current_uid = unsafe { libc::getuid() };
    // SAFETY: Passing a null buffer to `proc_listpids` queries the required byte size.
    let required_bytes =
        unsafe { libc::proc_listpids(PROC_UID_ONLY, current_uid, std::ptr::null_mut(), 0) };
    if required_bytes <= 0 {
        return Vec::new();
    }
    let capacity = (required_bytes as usize / size_of::<libc::pid_t>()) + 32;
    let mut pids = vec![0 as libc::pid_t; capacity];
    let buffer_bytes = (pids.len() * size_of::<libc::pid_t>()) as libc::c_int;
    // SAFETY: `pids` is valid for `buffer_bytes` writable bytes.
    let filled_bytes = unsafe {
        libc::proc_listpids(
            PROC_UID_ONLY,
            current_uid,
            pids.as_mut_ptr().cast(),
            buffer_bytes,
        )
    };
    if filled_bytes <= 0 {
        return Vec::new();
    }
    pids.truncate(filled_bytes as usize / size_of::<libc::pid_t>());
    pids
}

fn process_owns_tcp_socket(
    pid: libc::pid_t,
    target_local_port: u16,
    target_foreign_port: Option<u16>,
) -> bool {
    let fds = list_process_fds(pid);
    for fd_info in fds {
        if fd_info.proc_fdtype != libc::PROX_FDTYPE_SOCKET as u32 {
            continue;
        }
        if socket_fd_matches_tcp_endpoints(
            pid,
            fd_info.proc_fd,
            target_local_port,
            target_foreign_port,
        ) {
            return true;
        }
    }
    false
}

fn list_process_fds(pid: libc::pid_t) -> Vec<libc::proc_fdinfo> {
    // SAFETY: Querying size with a null buffer is the documented `proc_pidinfo` idiom.
    let required_bytes =
        unsafe { libc::proc_pidinfo(pid, libc::PROC_PIDLISTFDS, 0, std::ptr::null_mut(), 0) };
    if required_bytes <= 0 {
        return Vec::new();
    }
    let count = (required_bytes as usize / size_of::<libc::proc_fdinfo>()) + 8;
    // SAFETY: `proc_fdinfo` is a plain C struct valid when zero-initialized.
    let mut fds = vec![unsafe { zeroed::<libc::proc_fdinfo>() }; count];
    let buffer_bytes = (fds.len() * size_of::<libc::proc_fdinfo>()) as libc::c_int;
    // SAFETY: `fds` points to `buffer_bytes` writable bytes.
    let filled_bytes = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDLISTFDS,
            0,
            fds.as_mut_ptr().cast(),
            buffer_bytes,
        )
    };
    if filled_bytes <= 0 {
        return Vec::new();
    }
    fds.truncate(filled_bytes as usize / size_of::<libc::proc_fdinfo>());
    fds
}

fn socket_fd_matches_tcp_endpoints(
    pid: libc::pid_t,
    fd: i32,
    target_local_port: u16,
    target_foreign_port: Option<u16>,
) -> bool {
    let mut buffer = AlignedSocketFdInfoBuffer([0u8; SOCKET_FDINFO_BYTES]);
    // SAFETY: `buffer` is 8-byte aligned and exactly `sizeof(struct socket_fdinfo)` bytes.
    let written = unsafe {
        libc::proc_pidfdinfo(
            pid,
            fd,
            PROC_PIDFDSOCKETINFO,
            buffer.0.as_mut_ptr().cast(),
            SOCKET_FDINFO_BYTES as libc::c_int,
        )
    };
    if written < SOCKET_FDINFO_BYTES as libc::c_int {
        return false;
    }
    let family = read_ne_i32(&buffer.0, OFFSET_SOI_FAMILY);
    let kind = read_ne_i32(&buffer.0, OFFSET_SOI_KIND);
    if kind != SOCKINFO_TCP || (family != libc::AF_INET && family != libc::AF_INET6) {
        return false;
    }
    let socket_local_port = decode_darwin_sockinfo_port(&buffer.0, OFFSET_INSI_LPORT);
    if socket_local_port != target_local_port {
        return false;
    }
    match target_foreign_port {
        Some(expected_foreign_port) => {
            decode_darwin_sockinfo_port(&buffer.0, OFFSET_INSI_FPORT) == expected_foreign_port
        }
        None => true,
    }
}

fn read_ne_i32(bytes: &[u8], offset: usize) -> i32 {
    let slice: [u8; 4] = bytes[offset..offset + 4]
        .try_into()
        .expect("fixed ABI offset within 792-byte socket_fdinfo buffer");
    i32::from_ne_bytes(slice)
}

/// Darwin `in_sockinfo` stores `insi_lport` / `insi_fport` as network-byte-order
/// port numbers in the low 16 bits of a 32-bit `int`.
fn decode_darwin_sockinfo_port(bytes: &[u8], offset: usize) -> u16 {
    u16::from_be((read_ne_i32(bytes, offset) as u32) as u16)
}

fn read_proc_pidpath(pid: libc::pid_t) -> Option<String> {
    let mut path_buffer = vec![0u8; PROC_PIDPATH_MAX_BYTES];
    // SAFETY: `path_buffer` is valid for `PROC_PIDPATH_MAX_BYTES` writable bytes.
    let length = unsafe {
        libc::proc_pidpath(
            pid,
            path_buffer.as_mut_ptr().cast(),
            path_buffer.len() as u32,
        )
    };
    if length <= 0 {
        return None;
    }
    let path_slice = &path_buffer[..length as usize];
    let path_text = String::from_utf8_lossy(path_slice).trim().to_owned();
    (!path_text.is_empty()).then_some(path_text)
}

fn read_proc_bsdinfo(pid: libc::pid_t) -> Option<libc::proc_bsdinfo> {
    // SAFETY: `proc_bsdinfo` is a plain C struct valid when zero-initialized.
    let mut info: libc::proc_bsdinfo = unsafe { zeroed() };
    let expected_bytes = size_of::<libc::proc_bsdinfo>() as libc::c_int;
    // SAFETY: `info` is valid for `expected_bytes` writable bytes.
    let written = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            (&raw mut info).cast(),
            expected_bytes,
        )
    };
    (written >= expected_bytes).then_some(info)
}

fn bsdinfo_process_name(info: &libc::proc_bsdinfo) -> Option<String> {
    // Prefer `pbi_name` (up to 32 bytes) over 16-byte `pbi_comm`.
    c_char_array_to_string(&info.pbi_name).or_else(|| c_char_array_to_string(&info.pbi_comm))
}

fn c_char_array_to_string(raw: &[libc::c_char]) -> Option<String> {
    let bytes: Vec<u8> = raw
        .iter()
        .take_while(|&&ch| ch != 0)
        .map(|&ch| ch as u8)
        .collect();
    if bytes.is_empty() {
        return None;
    }
    let nul_terminated = [bytes.as_slice(), &[0u8]].concat();
    let name = CStr::from_bytes_with_nul(&nul_terminated)
        .ok()?
        .to_string_lossy()
        .trim()
        .to_owned();
    (!name.is_empty()).then_some(name)
}

/// Checks the process's own `.app` bundle first, then walks parent PIDs up to
/// `MAX_ANCESTOR_WALK_DEPTH` so a spawned Node/Python/CLI helper reports its
/// hosting macOS app (e.g. `Cursor`, `Visual Studio Code`, `Terminal`).
fn resolve_hosting_app_name(
    executable_path: Option<&str>,
    initial_parent_pid: Option<u32>,
) -> Option<String> {
    if let Some(app_name) = executable_path.and_then(extract_macos_app_bundle_name) {
        return Some(app_name);
    }
    let mut ancestor_pid = initial_parent_pid?;
    for _ in 0..MAX_ANCESTOR_WALK_DEPTH {
        if ancestor_pid <= 1 {
            return None;
        }
        let raw_pid = i32::try_from(ancestor_pid).ok()?;
        if let Some(path) = read_proc_pidpath(raw_pid)
            && let Some(app_name) = extract_macos_app_bundle_name(&path)
        {
            return Some(app_name);
        }
        let next_parent = read_proc_bsdinfo(raw_pid)?.pbi_ppid;
        if next_parent == ancestor_pid {
            return None;
        }
        ancestor_pid = next_parent;
    }
    None
}
