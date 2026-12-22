//! Daemon-attributed ranged payload transfer orchestration over
//! `model-library`'s pure digest, response, segment, verification, and staged
//! file primitives.

pub(crate) mod payload_segment_transfer;
pub(crate) mod payload_transfer;
pub(crate) mod payload_transfer_window;

pub(crate) use model_library::download::transfer::{
    payload_response, payload_transfer_segment, payload_verification, slow_stream_watch,
    staged_file,
};
pub use model_library::{DownloadFileDigest, DownloadPayloadTransferError};
pub use payload_transfer::{DownloadPayloadTransfer, DownloadPayloadTransferOutcome};
