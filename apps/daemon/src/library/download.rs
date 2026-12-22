//! Download pipeline: daemon-level coordination, HTTP endpoint, attributed
//! manifest preflight, publication, and transfer orchestration over
//! `model-library`'s durable stores and preflight primitives.

pub(crate) mod coordinator;
pub(crate) mod endpoint;
pub(crate) mod manifest_preflight;
pub(crate) mod publication;
pub(crate) mod transfer;

#[cfg(test)]
mod executable_preflight_tests;
#[cfg(test)]
mod manifest_preflight_tests;

pub use coordinator::installed_model_removal::InstalledModelRemovalError;
pub use coordinator::queue_controls::DownloadEnqueueOutcome;
pub use coordinator::{LibraryDownloadCoordinator, LibraryDownloadCoordinatorError};
pub(crate) use endpoint::library_download_routes;
pub use manifest_preflight::{DownloadManifestPreflight, DownloadManifestPreflightError};
pub(crate) use model_library::download::{job, queue};
pub use model_library::{
    DiskCapacityQuery, DownloadDiskCapacityCheck, DownloadDiskPreflight,
    DownloadDiskPreflightError, DownloadExecutablePreflight, DownloadExecutablePreflightError,
    DownloadProgressSnapshot, DownloadPublicationRefresh, Fs4DiskCapacityQuery,
};
pub use publication::{DownloadPublication, DownloadPublicationError};
