//! Verifies staged payloads against immutable provider digests before publication.

use std::{
    fs::{File, OpenOptions},
    io::{BufReader, Read},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

use sha1::Sha1;
use sha2::{Digest, Sha256};

use super::{DownloadFileDigest, DownloadPayloadTransferError};
use crate::library::DownloadJob;
use crate::library::download::job::store::filesystem::safely_join_existing_path;

pub(super) fn verify_download_job(
    models_directory: &Path,
    download_job: &DownloadJob,
) -> Result<(), DownloadPayloadTransferError> {
    let staging_directory = download_job.staging_directory(models_directory);
    verify_download_job_at_directory(&staging_directory, download_job)
}

pub(in crate::library::download) fn verify_download_job_at_directory(
    download_directory: &Path,
    download_job: &DownloadJob,
) -> Result<(), DownloadPayloadTransferError> {
    // Check cheap file metadata and byte lengths across every file first so a
    // stale multi-gigabyte model fails in milliseconds before hashing weights.
    for download_file in download_job.files() {
        verify_file_metadata_at_directory(
            download_directory,
            download_file.relative_path(),
            download_file.expected_bytes(),
        )?;
    }
    for download_file in download_job.files() {
        verify_file_at_directory(
            download_directory,
            download_file.relative_path(),
            download_file.expected_bytes(),
            download_file.expected_digest(),
        )?;
    }
    Ok(())
}

pub(in crate::library) fn verify_file_metadata_at_directory(
    root_directory: &Path,
    relative_path: &str,
    expected_bytes: u64,
) -> Result<(), DownloadPayloadTransferError> {
    let _verified_file = open_verified_regular_file(root_directory, relative_path, expected_bytes)?;
    Ok(())
}

pub(in crate::library) fn verify_file_at_directory(
    root_directory: &Path,
    relative_path: &str,
    expected_bytes: u64,
    expected_digest: &DownloadFileDigest,
) -> Result<(), DownloadPayloadTransferError> {
    let file = open_verified_regular_file(root_directory, relative_path, expected_bytes)?;
    let actual_digest = hash_file(file, expected_bytes, expected_digest)?;
    if actual_digest != expected_digest.hex() {
        return Err(checksum_mismatch(relative_path));
    }
    Ok(())
}

fn open_verified_regular_file(
    root_directory: &Path,
    relative_path: &str,
    expected_bytes: u64,
) -> Result<File, DownloadPayloadTransferError> {
    let file_path = safely_join_existing_path(root_directory, Path::new(relative_path))?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&file_path)
        .map_err(DownloadPayloadTransferError::WritePayload)?;
    let metadata = file
        .metadata()
        .map_err(DownloadPayloadTransferError::WritePayload)?;
    if !metadata.is_file() || metadata.len() != expected_bytes {
        return Err(checksum_mismatch(relative_path));
    }
    Ok(file)
}

fn checksum_mismatch(relative_path: &str) -> DownloadPayloadTransferError {
    DownloadPayloadTransferError::ChecksumMismatch {
        relative_path: relative_path.to_owned(),
    }
}

fn hash_file(
    staged_file: File,
    expected_bytes: u64,
    expected_digest: &DownloadFileDigest,
) -> Result<String, DownloadPayloadTransferError> {
    let mut reader = BufReader::with_capacity(1_000_000, staged_file);
    let mut read_bytes = vec![0_u8; 1_000_000];
    match expected_digest {
        DownloadFileDigest::Sha256(_) => {
            let mut digest = Sha256::new();
            copy_into_digest(&mut reader, &mut read_bytes, &mut digest)?;
            Ok(lowercase_hex::encode_lowercase_hex(
                digest.finalize().as_ref(),
            ))
        }
        DownloadFileDigest::GitBlobSha1(_) => {
            let mut digest = Sha1::new();
            digest.update(format!("blob {expected_bytes}\0").as_bytes());
            copy_into_digest(&mut reader, &mut read_bytes, &mut digest)?;
            Ok(lowercase_hex::encode_lowercase_hex(
                digest.finalize().as_ref(),
            ))
        }
    }
}

fn copy_into_digest<DigestOwner: Digest>(
    reader: &mut BufReader<File>,
    read_bytes: &mut [u8],
    digest: &mut DigestOwner,
) -> Result<(), DownloadPayloadTransferError> {
    loop {
        let read_byte_count = reader
            .read(read_bytes)
            .map_err(DownloadPayloadTransferError::WritePayload)?;
        if read_byte_count == 0 {
            return Ok(());
        }
        digest.update(&read_bytes[..read_byte_count]);
    }
}
