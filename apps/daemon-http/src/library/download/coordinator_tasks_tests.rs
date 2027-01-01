use std::io;

use crate::library::{
    DownloadDiskPreflightError, DownloadExecutablePreflightError, DownloadJobPublicErrorCode,
    DownloadManifestPreflightError, HuggingFaceHubError,
};

use super::preflight_public_error;

#[test]
fn should_classify_specific_disk_gated_and_unexecutable_preflight_errors() {
    assert_eq!(
        preflight_public_error(&DownloadManifestPreflightError::Disk(
            DownloadDiskPreflightError::ExactManifestRequired,
        )),
        DownloadJobPublicErrorCode::InsufficientDisk,
    );
    assert_eq!(
        preflight_public_error(&DownloadManifestPreflightError::Hub(
            HuggingFaceHubError::DownloadGated,
        )),
        DownloadJobPublicErrorCode::DownloadGated,
    );
    assert_eq!(
        preflight_public_error(&DownloadManifestPreflightError::ExecutableIdentity(
            DownloadExecutablePreflightError::NotExecutable("missing config.json".to_owned(),),
        )),
        DownloadJobPublicErrorCode::ModelNotExecutable,
    );
}

#[test]
fn should_preserve_hub_gate_classification_when_executable_preflight_hits_gated_repository() {
    let executable_gate_hub_error = DownloadManifestPreflightError::ExecutableIdentity(
        DownloadExecutablePreflightError::Hub(HuggingFaceHubError::DownloadGated),
    );
    assert_eq!(
        preflight_public_error(&executable_gate_hub_error),
        DownloadJobPublicErrorCode::DownloadGated,
    );
}

#[test]
fn should_fall_back_to_download_failed_for_transport_status_and_local_attribution_errors() {
    assert_eq!(
        preflight_public_error(&DownloadManifestPreflightError::Hub(
            HuggingFaceHubError::UnexpectedStatus { status: 503 },
        )),
        DownloadJobPublicErrorCode::DownloadFailed,
    );
    assert_eq!(
        preflight_public_error(&DownloadManifestPreflightError::ExecutableIdentity(
            DownloadExecutablePreflightError::Hub(HuggingFaceHubError::RevisionMismatch),
        )),
        DownloadJobPublicErrorCode::DownloadFailed,
    );
    assert_eq!(
        preflight_public_error(&DownloadManifestPreflightError::Attribution(
            io::Error::other("log disk full"),
        )),
        DownloadJobPublicErrorCode::DownloadFailed,
    );
}
