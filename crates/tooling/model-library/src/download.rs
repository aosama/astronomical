//! Durable download jobs, queues, preflights, publication provenance, and
//! payload transfer primitives.

pub mod disk_preflight;
#[cfg(test)]
mod disk_preflight_tests;
pub mod executable_preflight;
pub mod job;
// The only module in model-library that needs unsafe code: querying macOS
// CoreFoundation's `kCFURLVolumeAvailableCapacityForImportantUsageKey` so APFS
// purgeable space is counted for downloads (#3710). Every block carries its
// SAFETY argument; the rest of the crate stays under the workspace's deny.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod macos_volume_capacity;
pub mod progress_snapshot;
pub mod publication_provenance;
pub mod publication_refresh;
pub mod queue;
pub mod transfer;
