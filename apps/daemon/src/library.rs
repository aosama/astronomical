//! Release-bundled model catalog and its local Library REST boundary.

pub(crate) mod application;
pub(crate) mod catalog;
pub(crate) mod crypto_provider;
#[cfg(test)]
pub(crate) mod discovered_model_test_support;
pub(crate) mod download;
pub(crate) mod hub;
pub(crate) mod model_discovery_refresh;
pub(crate) mod model_folder_busy;
pub(crate) mod model_folder_trash;
pub(crate) mod model_folder_watch;
pub(crate) mod model_updates;
pub(crate) mod neural_engine_prewarm;
mod removal_endpoint;
mod reveal_endpoint;

pub(crate) use catalog::{
    CatalogEntryProjection, library_catalog_routes, project_catalog_entries,
    requestable_model_id_from_huggingface_id,
};
pub use catalog::{
    DownloadCatalog, DownloadCatalogCapabilities, DownloadCatalogEntry, DownloadCatalogError,
    DownloadCatalogFamily, DownloadCatalogRole,
};
pub(crate) use catalog::{is_valid_huggingface_id, is_valid_immutable_revision};
pub use download::job::{
    DownloadJob, DownloadJobError, DownloadJobFile, DownloadJobState, yields_library_to,
};
pub use download::job::{DownloadJobPublicErrorCode, DownloadJobStore, DownloadJobStoreError};
pub(crate) use download::library_download_routes;
pub use download::transfer::payload_transfer::DownloadTransferControl;
pub use download::transfer::payload_transfer_segment::PAYLOAD_TRANSFER_SEGMENT_BYTES;
pub use download::transfer::payload_transfer_window::MAXIMUM_CONCURRENT_PAYLOAD_TRANSFERS;
pub use download::transfer::{DownloadFileDigest, DownloadPayloadTransfer};
pub use download::transfer::{DownloadPayloadTransferError, DownloadPayloadTransferOutcome};
pub use download::{
    DiskCapacityQuery, DownloadDiskCapacityCheck, DownloadDiskPreflight,
    DownloadDiskPreflightError, DownloadEnqueueOutcome, DownloadExecutablePreflight,
    DownloadExecutablePreflightError, DownloadManifestPreflight, DownloadManifestPreflightError,
    DownloadPathSelection, DownloadProgressSnapshot, DownloadPublication, DownloadPublicationError,
    DownloadPublicationRefresh, Fs4DiskCapacityQuery, LibraryDownloadCoordinator,
    LibraryDownloadCoordinatorError,
};
pub use hub::{
    HubHttpMethod, HubHttpRequest, HubHttpResponse, HubHttpResponseError, HubLatestModelRevision,
    HubManifestFile, HubPayloadByteStream, HubPayloadFuture, HubPayloadRequest, HubPayloadResponse,
    HubPayloadTransport, HubTransport, HubTransportError, HubTransportFuture, HuggingFaceHub,
    HuggingFaceHubError, HuggingFaceHubLimits, HuggingFaceManifest,
};
pub use hub::{ReqwestHubTransport, ReqwestHubTransportBuildError};
pub(crate) use removal_endpoint::library_removal_routes;
pub(crate) use reveal_endpoint::library_reveal_routes;
