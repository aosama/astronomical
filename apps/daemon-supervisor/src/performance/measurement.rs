//! Builds and validates operation-specific daemon performance measurements.

use std::io;

use crate::performance::download_attribution::{
    DaemonDownloadMeasurementDetail, DaemonDownloadOperationDetail, is_safe_relative_path,
};
use crate::{DaemonPerformanceMeasurement, DaemonPerformanceOperation};

impl DaemonPerformanceMeasurement {
    fn with_download_detail(
        mut self,
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
        operation_detail: DaemonDownloadOperationDetail,
    ) -> io::Result<Self> {
        self.download_detail = Some(DaemonDownloadMeasurementDetail::new(
            huggingface_id,
            revision,
            operation_detail,
        )?);
        Ok(self)
    }

    pub fn with_disk_preflight(
        self,
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
        required_bytes: u64,
        available_bytes: u64,
    ) -> io::Result<Self> {
        self.with_download_detail(
            huggingface_id,
            revision,
            DaemonDownloadOperationDetail::DiskPreflight {
                required_bytes,
                available_bytes,
            },
        )
    }

    pub fn with_manifest_fetch(
        self,
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
        manifest_file_count: usize,
        manifest_total_bytes: u64,
    ) -> io::Result<Self> {
        self.with_download_detail(
            huggingface_id,
            revision,
            DaemonDownloadOperationDetail::ManifestFetch {
                manifest_file_count,
                manifest_total_bytes,
            },
        )
    }

    pub fn with_file_transfer(
        self,
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
        relative_file_path: impl Into<String>,
        resume_offset_bytes: u64,
        transferred_bytes: u64,
    ) -> io::Result<Self> {
        let relative_file_path = relative_file_path.into();
        if !is_safe_relative_path(&relative_file_path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "daemon attribution requires a bounded safe relative file path",
            ));
        }
        self.with_download_detail(
            huggingface_id,
            revision,
            DaemonDownloadOperationDetail::FileTransfer {
                relative_file_path,
                resume_offset_bytes,
                transferred_bytes,
            },
        )
    }

    pub fn with_verification(
        self,
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
        verified_file_count: usize,
        verified_bytes: u64,
    ) -> io::Result<Self> {
        self.with_download_detail(
            huggingface_id,
            revision,
            DaemonDownloadOperationDetail::Verification {
                verified_file_count,
                verified_bytes,
            },
        )
    }

    pub fn with_publication(
        self,
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
    ) -> io::Result<Self> {
        self.with_download_detail(
            huggingface_id,
            revision,
            DaemonDownloadOperationDetail::Publication {},
        )
    }

    pub fn with_discovery_refresh(
        self,
        huggingface_id: impl Into<String>,
        revision: impl Into<String>,
    ) -> io::Result<Self> {
        self.with_download_detail(
            huggingface_id,
            revision,
            DaemonDownloadOperationDetail::DiscoveryRefresh {},
        )
    }

    pub(super) fn matches_operation(&self, operation: DaemonPerformanceOperation) -> bool {
        matches!(
            (
                operation,
                self.download_detail
                    .as_ref()
                    .map(|detail| &detail.operation_detail)
            ),
            (DaemonPerformanceOperation::LibraryCatalogLoad, None)
                | (
                    DaemonPerformanceOperation::DiskPreflight,
                    Some(DaemonDownloadOperationDetail::DiskPreflight { .. })
                )
                | (
                    DaemonPerformanceOperation::ManifestFetch,
                    Some(DaemonDownloadOperationDetail::ManifestFetch { .. })
                )
                | (
                    DaemonPerformanceOperation::ExecutablePreflight,
                    Some(DaemonDownloadOperationDetail::ExecutablePreflight { .. })
                )
                | (
                    DaemonPerformanceOperation::FileTransfer,
                    Some(DaemonDownloadOperationDetail::FileTransfer { .. })
                )
                | (
                    DaemonPerformanceOperation::Verification,
                    Some(DaemonDownloadOperationDetail::Verification { .. })
                )
                | (
                    DaemonPerformanceOperation::Publication,
                    Some(DaemonDownloadOperationDetail::Publication { .. })
                )
                | (
                    DaemonPerformanceOperation::DiscoveryRefresh,
                    Some(DaemonDownloadOperationDetail::DiscoveryRefresh { .. })
                )
        )
    }
}
