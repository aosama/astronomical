//! MLX-free, HTTP-server-free local model library domain (issue #3378).
//!
//! Owns catalog matching and projection, the Hugging Face Hub client and
//! transports, durable download job/queue stores, disk and executable
//! preflights, payload segment/digest/staging primitives, local model-update
//! state and adoption, and Neural Engine prewarm stamp/signing metadata.

pub mod catalog;
pub mod crypto_provider;
#[cfg(any(test, feature = "test-support"))]
pub mod discovered_model_test_support;
pub mod download;
pub mod hub;
pub mod model_folder_trash;
pub mod model_updates;
pub mod neural_engine_prewarm;

pub use catalog::{
    CatalogEntryProjection, DownloadCatalog, DownloadCatalogCapabilities, DownloadCatalogEntry,
    DownloadCatalogError, DownloadCatalogFamily, DownloadCatalogRole, is_valid_huggingface_id,
    is_valid_immutable_revision, project_catalog_entries, requestable_model_id_from_huggingface_id,
};
pub use download::disk_preflight::{
    DiskCapacityQuery, DownloadDiskCapacityCheck, DownloadDiskPreflight,
    DownloadDiskPreflightError, Fs4DiskCapacityQuery,
};
pub use download::executable_preflight::{
    DownloadExecutablePreflight, DownloadExecutablePreflightError,
};
pub use download::job::{
    DownloadJob, DownloadJobError, DownloadJobFile, DownloadJobPublicErrorCode, DownloadJobState,
    DownloadJobStore, DownloadJobStoreError, is_safe_relative_path, yields_library_to,
};
pub use download::progress_snapshot::DownloadProgressSnapshot;
pub use download::publication_refresh::DownloadPublicationRefresh;
pub use download::transfer::error::DownloadPayloadTransferError;
pub use download::transfer::file_digest::DownloadFileDigest;
pub use download::transfer::payload_transfer_segment::PAYLOAD_TRANSFER_SEGMENT_BYTES;
pub use download_catalog::DownloadPathSelection;
pub use hub::{
    HubHttpMethod, HubHttpRequest, HubHttpResponse, HubHttpResponseError, HubLatestModelRevision,
    HubManifestFile, HubPayloadByteStream, HubPayloadFuture, HubPayloadRequest, HubPayloadResponse,
    HubPayloadTransport, HubTransport, HubTransportError, HubTransportFuture, HuggingFaceHub,
    HuggingFaceHubError, HuggingFaceHubLimits, HuggingFaceManifest, ReqwestHubTransport,
    ReqwestHubTransportBuildError,
};
