//! Release-bundled model catalog and its local Library REST boundary.
//!
//! Pure catalog matching, Hugging Face Hub access, durable download stores,
//! update persistence, and Neural Engine prewarm metadata live in the MLX-free
//! `model-library` crate and are re-exported here alongside the daemon's HTTP
//! endpoints and attributed background coordinators.

pub(crate) mod application;
pub(crate) mod catalog;
pub(crate) mod download;
pub(crate) mod model_discovery_refresh;
pub(crate) mod model_folder_busy;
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
    DownloadCatalog, DownloadCatalogEntry, DownloadCatalogError, DownloadCatalogFamily,
    DownloadCatalogRole,
};
pub(crate) use catalog::{is_valid_huggingface_id, is_valid_immutable_revision};
pub(crate) use download::library_download_routes;
pub use download::transfer::payload_transfer::DownloadTransferControl;
pub use download::transfer::payload_transfer_window::MAXIMUM_CONCURRENT_PAYLOAD_TRANSFERS;
pub use download::transfer::{
    DownloadFileDigest, DownloadPayloadTransfer, DownloadPayloadTransferError,
    DownloadPayloadTransferOutcome,
};
pub use download::{
    DiskCapacityQuery, DownloadDiskCapacityCheck, DownloadDiskPreflight,
    DownloadDiskPreflightError, DownloadEnqueueOutcome, DownloadExecutablePreflight,
    DownloadExecutablePreflightError, DownloadManifestPreflight, DownloadManifestPreflightError,
    DownloadProgressSnapshot, DownloadPublication, DownloadPublicationError,
    DownloadPublicationRefresh, Fs4DiskCapacityQuery, LibraryDownloadCoordinator,
    LibraryDownloadCoordinatorError,
};
pub(crate) use model_library::crypto_provider;
#[cfg(test)]
pub(crate) use model_library::discovered_model_test_support;
pub(crate) use model_library::model_folder_trash;
pub use model_library::{
    DownloadJob, DownloadJobError, DownloadJobFile, DownloadJobPublicErrorCode, DownloadJobState,
    DownloadJobStore, DownloadJobStoreError, HubHttpMethod, HubHttpRequest, HubHttpResponse,
    HubHttpResponseError, HubLatestModelRevision, HubManifestFile, HubPayloadByteStream,
    HubPayloadFuture, HubPayloadRequest, HubPayloadResponse, HubPayloadTransport, HubTransport,
    HubTransportError, HubTransportFuture, HuggingFaceHub, HuggingFaceHubError,
    HuggingFaceHubLimits, HuggingFaceManifest, PAYLOAD_TRANSFER_SEGMENT_BYTES, ReqwestHubTransport,
    ReqwestHubTransportBuildError, is_safe_relative_path, yields_library_to,
};
pub(crate) use removal_endpoint::library_removal_routes;
pub(crate) use reveal_endpoint::library_reveal_routes;
