//! The VNC server address Tart prints when it boots a VM.
//!
//! `tart run --vnc-experimental` writes a line such as
//! `VNC server is running at vnc://:<password>@127.0.0.1:53992` (or
//! `Opening vnc://...` without `--no-graphics`). The password is new for every
//! boot and only reaches this machine's loopback address, but it is still
//! kept out of anything printed: only the port is shown.

/// Where and how to reach one running VM's screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VncConnection {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) password: String,
}

impl VncConnection {
    /// The server argument vncdotool expects: `host::port` (two colons mean a
    /// port number, one would mean a display number).
    pub(crate) fn vncdotool_server(&self) -> String {
        format!("{}::{}", self.host, self.port)
    }
}

/// The last VNC address in Tart's output, or None while there is none yet.
/// The last wins because a log kept across boots holds older addresses.
pub(crate) fn connection_from_tart_output(tart_output: &str) -> Option<VncConnection> {
    let mut latest_connection = None;
    for output_line in tart_output.lines() {
        if let Some(connection) = connection_from_line(output_line) {
            latest_connection = Some(connection);
        }
    }
    latest_connection
}

fn connection_from_line(output_line: &str) -> Option<VncConnection> {
    let after_scheme = &output_line[output_line.find("vnc://")? + "vnc://".len()..];
    let (credentials, address_and_rest) = after_scheme.split_once('@')?;
    let password = credentials.strip_prefix(':')?.to_owned();
    let (host, port_and_rest) = address_and_rest.split_once(':')?;
    let port_digits: String = port_and_rest
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    let port = port_digits.parse::<u16>().ok()?;
    if host.is_empty() || password.is_empty() {
        return None;
    }
    Some(VncConnection {
        host: host.to_owned(),
        port,
        password,
    })
}

#[cfg(test)]
#[path = "vnc_connection_tests.rs"]
mod vnc_connection_tests;
