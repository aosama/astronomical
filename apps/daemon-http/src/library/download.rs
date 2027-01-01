//! Download pipeline: daemon-level coordination, HTTP endpoint, attributed
//! manifest preflight, publication, and transfer orchestration over
//! `model-library`'s durable stores and preflight primitives.

pub mod coordinator;
pub mod endpoint;
pub mod manifest_preflight;
pub mod publication;
pub mod transfer;

pub use coordinator::installed_model_removal::InstalledModelRemovalError;
pub use coordinator::queue_controls::DownloadEnqueueOutcome;
pub use coordinator::{LibraryDownloadCoordinator, LibraryDownloadCoordinatorError};
pub use endpoint::library_download_routes;
pub use manifest_preflight::{DownloadManifestPreflight, DownloadManifestPreflightError};
pub use model_library::download::{job, queue};
pub use model_library::{
    DiskCapacityQuery, DownloadDiskCapacityCheck, DownloadDiskPreflight,
    DownloadDiskPreflightError, DownloadExecutablePreflight, DownloadExecutablePreflightError,
    DownloadProgressSnapshot, DownloadPublicationRefresh, Fs4DiskCapacityQuery,
};
pub use publication::{DownloadPublication, DownloadPublicationError};
