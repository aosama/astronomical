//! Pure ranged-payload transfer building blocks: digests, response validation,
//! segment planning/assembly, digest verification, slow-stream detection, and
//! staged file handling.

pub mod error;
pub mod file_digest;
pub mod payload_response;
pub mod payload_transfer_segment;
pub mod payload_verification;
pub mod slow_stream_watch;
pub mod staged_file;

pub use error::DownloadPayloadTransferError;
pub use file_digest::DownloadFileDigest;
