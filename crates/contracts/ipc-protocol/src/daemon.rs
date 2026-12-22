//! Daemon-side IPC transport, listener, client, and protocol types.

pub(crate) mod base64_bytes;
pub(crate) mod daemon_client;
pub(crate) mod daemon_listener;
pub(crate) mod daemon_protocol;
#[cfg(test)]
mod daemon_protocol_tests;
pub(crate) mod daemon_transport_error;
