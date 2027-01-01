//! Validated download-specific fields embedded in daemon performance records.

use std::io;

use serde::Serialize;

use download_catalog::{is_valid_huggingface_id, is_valid_immutable_revision};

#[derive(Clone, Debug, Serialize)]
pub struct DaemonDownloadMeasurementDetail {
    huggingface_id: String,
    revision: String,
    #[serde(flatten)]
    pub operation_detail: DaemonDownloadOperationDetail,
}

impl DaemonDownloadMeasurementDetail {
    pub fn new(
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
        operation_detail: DaemonDownloadOperationDetail,
    ) -> io::Result<Self> {
        let huggingface_id = huggingface_id.into();
        let revision = revision.into();
        if !is_valid_huggingface_id(&huggingface_id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "daemon attribution requires a validated Hugging Face identity",
            ));
        }
        if !is_valid_immutable_revision(&revision) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "daemon attribution requires a validated immutable revision",
            ));
        }
        Ok(Self::validated(huggingface_id, revision, operation_detail))
    }

    pub fn validated(
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
        operation_detail: DaemonDownloadOperationDetail,
    ) -> Self {
        Self {
            huggingface_id: huggingface_id.into(),
            revision: revision.into(),
            operation_detail,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum DaemonDownloadOperationDetail {
    DiskPreflight {
        required_bytes: u64,
        available_bytes: u64,
    },
    ManifestFetch {
        manifest_file_count: usize,
        manifest_total_bytes: u64,
    },
    ExecutablePreflight {
        manifest_file_count: usize,
    },
    FileTransfer {
        relative_file_path: String,
        resume_offset_bytes: u64,
        transferred_bytes: u64,
    },
    Verification {
        verified_file_count: usize,
        verified_bytes: u64,
    },
    Publication {},
    DiscoveryRefresh {},
}

pub fn is_safe_relative_path(relative_path: &str) -> bool {
    model_library::is_safe_relative_path(relative_path)
}
