//! OS-verified local client attribution, live activity tracking, bounded
//! metadata-only request history, and the external-API pause switch (#3319).

pub(crate) mod activity_monitor;
pub(crate) mod http_middleware;
#[cfg(target_os = "linux")]
mod linux_peer_lookup;
#[cfg(target_os = "macos")]
mod macos_peer_lookup;
pub(crate) mod peer_attribution;

#[cfg(test)]
mod client_activity_tests;

pub use activity_monitor::ClientActivityMonitor;
