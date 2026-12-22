//! Failure taxonomy shared by payload segment assembly, response validation,
//! digest verification, and daemon-level ranged transfer orchestration.

use thiserror::Error;

use crate::{DownloadJobStoreError, HubTransportError};

#[derive(Debug, Error)]
pub enum DownloadPayloadTransferError {
    #[error("durable download state failed: {0}")]
    JobStore(#[from] DownloadJobStoreError),
    #[error("download job is not ready for payload transfer")]
    InvalidJobState,
    #[error("payload transport failed: {0}")]
    Transport(#[from] HubTransportError),
    #[error("payload response status or range framing is invalid")]
    InvalidRangeResponse,
    #[error("the repository requires authentication or gated access")]
    DownloadGated,
    #[error("payload response exceeds or does not reach its manifest size")]
    InvalidPayloadLength,
    #[error("failed to write staged payload: {0}")]
    WritePayload(#[source] std::io::Error),
    #[error("payload digest for {relative_path} does not match provider evidence")]
    ChecksumMismatch { relative_path: String },
    #[error("daemon performance attribution failed: {0}")]
    Attribution(#[source] std::io::Error),
    #[error("download task failed: {0}")]
    Task(#[source] tokio::task::JoinError),
}
