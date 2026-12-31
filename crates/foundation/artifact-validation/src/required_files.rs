use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

use super::shared_blob_resolution;
use super::validated_artifact;
use super::validated_artifact::ValidatedRequiredFile;
use super::{ArtifactValidationError, RequiredFileProfile, ValidatedWeightsFile};

const CAPTURE_BUFFER_SIZE_BYTES: usize = 64 * 1024;
const CONFIG_FILE_NAME: &str = "config.json";
const TOKENIZER_FILE_NAME: &str = "tokenizer.json";
const TIKTOKEN_MODEL_FILE_NAME: &str = "tiktoken.model";
const TOKENIZER_CONFIG_FILE_NAME: &str = "tokenizer_config.json";

/// Maximum file size for which we capture bytes during validation so runtime
/// loading never reopens mutable paths. The Qwen3.5-MoE tokenizer is about 20 MB;
/// this bound covers it and config.json with fixed headroom while preventing
/// unbounded trust-boundary reads.
const MAXIMUM_CAPTURED_FILE_SIZE_BYTES: u64 = 32 * 1024 * 1024;

pub fn validate_required_files(
    model_directory: &Path,
    required_file_profiles: &[RequiredFileProfile],
) -> Result<HashMap<String, ValidatedRequiredFile>, ArtifactValidationError> {
    let mut required_file_paths = HashMap::with_capacity(required_file_profiles.len());
    for required_file_profile in required_file_profiles {
        // A profile name owns exactly one retained descriptor. Reject a repeat
        // before validating its conflicting metadata or replacing the first file.
        if required_file_paths.contains_key(&required_file_profile.file_name) {
            return Err(ArtifactValidationError::DuplicateProfileFileName {
                file_name: required_file_profile.file_name.clone(),
            });
        }
        let required_file_path = validate_required_file(model_directory, required_file_profile)?;
        required_file_paths.insert(required_file_profile.file_name.clone(), required_file_path);
    }

    Ok(required_file_paths)
}

pub fn read_bounded_required_file_bytes(
    required_file: &ValidatedRequiredFile,
    maximum_size_bytes: u64,
) -> Result<Vec<u8>, ArtifactValidationError> {
    let actual_size_bytes = required_file.size_bytes();
    if actual_size_bytes > maximum_size_bytes {
        return Err(ArtifactValidationError::BoundedRequiredFileTooLarge {
            file_name: required_file.file_name().to_owned(),
            actual_size_bytes,
            maximum_size_bytes,
        });
    }

    // Conversion and allocation are fallible even after the caller's u64 bound,
    // especially on platforms whose address space is narrower than the file size.
    let required_file_size = usize::try_from(actual_size_bytes).map_err(|source| {
        ArtifactValidationError::ReadBoundedRequiredFile {
            file_name: required_file.file_name().to_owned(),
            source: io::Error::new(io::ErrorKind::InvalidData, source),
        }
    })?;
    let mut required_file_bytes = Vec::new();
    required_file_bytes
        .try_reserve_exact(required_file_size)
        .map_err(|source| ArtifactValidationError::ReadBoundedRequiredFile {
            file_name: required_file.file_name().to_owned(),
            source: io::Error::other(source),
        })?;
    required_file_bytes.resize(required_file_size, 0);

    // Positional exact reading ignores descriptor cursor state and never reopens
    // the mutable artifact pathname after validation retained this descriptor.
    required_file
        .file()
        .read_exact_at(&mut required_file_bytes, 0)
        .map_err(|source| ArtifactValidationError::ReadBoundedRequiredFile {
            file_name: required_file.file_name().to_owned(),
            source,
        })?;
    Ok(required_file_bytes)
}

pub fn validate_required_file(
    model_directory: &Path,
    required_file_profile: &RequiredFileProfile,
) -> Result<ValidatedRequiredFile, ArtifactValidationError> {
    validate_required_file_relative_path(&required_file_profile.file_name)?;
    let canonical_model_directory = canonicalize_model_directory(model_directory);
    let required_file_path = canonical_model_directory.join(&required_file_profile.file_name);
    tracing::debug!(
        model_directory = %model_directory.display(),
        required_file_name = %required_file_profile.file_name,
        resolved_path = %required_file_path.display(),
        "validating required file"
    );
    let path_metadata =
        inspect_required_file_path(&required_file_path, &required_file_profile.file_name)?;

    // Ordinary model directories remain symlink-free. Hugging Face snapshots are
    // the one safe exception because their files intentionally point into the
    // sibling immutable `blobs/` directory.
    let required_file_open_path = resolve_required_file_open_path(
        &canonical_model_directory,
        &required_file_path,
        &required_file_profile.file_name,
        &path_metadata,
    )?;
    let (file, file_metadata) = open_regular_required_file(
        &required_file_open_path,
        &path_metadata,
        &required_file_profile.file_name,
    )?;

    let actual_size_bytes = file_metadata.len();
    ensure_required_file_size_matches(required_file_profile, actual_size_bytes)?;

    let captured_bytes =
        capture_required_file_bytes(required_file_profile, &file, actual_size_bytes)?;
    let final_file_metadata =
        file.metadata().map_err(
            |source| ArtifactValidationError::ReadRequiredFileForCapture {
                file_name: required_file_profile.file_name.clone(),
                source,
            },
        )?;
    ensure_validated_file_identity_unchanged(
        &required_file_profile.file_name,
        &final_file_metadata,
        &file_metadata,
    )?;

    Ok(ValidatedRequiredFile::new(
        file,
        validated_artifact::validated_file_identity(&file_metadata),
        required_file_profile.file_name.clone(),
        actual_size_bytes,
        captured_bytes,
    ))
}

/// Install layouts may reach the validator through a path form other than
/// the artifact's real location — a symlink-farm install directory that
/// points at a Hugging Face snapshot, for example. Validation must judge
/// the artifact, not the path form, so the directory is canonicalized
/// here: the Hugging Face snapshot resolver recognizes the snapshot
/// layout from the canonical path, and every downstream control
/// (blob-directory containment, O_NOFOLLOW opens, snapshot-tree record
/// authentication) keeps operating on that canonical base. Best effort by
/// contract: when the directory cannot be canonicalized the original path
/// is used, and the existing per-file checks report the failure exactly
/// as before.
fn canonicalize_model_directory(model_directory: &Path) -> PathBuf {
    fs::canonicalize(model_directory).unwrap_or_else(|_| model_directory.to_path_buf())
}

/// Reads the metadata of the required file's own path without following a
/// final symlink, so the caller can tell a snapshot symlink from a regular
/// file before opening anything.
fn inspect_required_file_path(
    required_file_path: &Path,
    required_file_name: &str,
) -> Result<fs::Metadata, ArtifactValidationError> {
    fs::symlink_metadata(required_file_path).map_err(|source| {
        tracing::debug!(
            file = %required_file_path.display(),
            error = %source,
            "symlink_metadata failed"
        );
        ArtifactValidationError::InspectRequiredFile {
            file_name: required_file_name.to_owned(),
            source,
        }
    })
}

/// Opens the resolved file and returns it with the metadata read from the
/// open descriptor, rejecting anything that is not a regular file. The open
/// uses O_NOFOLLOW on the resolved blob itself: if the final path changes
/// after validation, the kernel rejects it instead of following it.
fn open_regular_required_file(
    required_file_open_path: &Path,
    path_metadata: &fs::Metadata,
    required_file_name: &str,
) -> Result<(File, fs::Metadata), ArtifactValidationError> {
    tracing::debug!(
        open_path = %required_file_open_path.display(),
        is_file = path_metadata.file_type().is_file(),
        is_symlink = path_metadata.file_type().is_symlink(),
        "attempting to open file"
    );
    let file =
        open_read_only_without_following_symlinks(required_file_open_path).map_err(|source| {
            tracing::debug!(
                file_name = %required_file_name,
                io_error = %source,
                "validate_required_file open failed"
            );
            ArtifactValidationError::InspectRequiredFile {
                file_name: required_file_name.to_owned(),
                source,
            }
        })?;
    let file_metadata =
        file.metadata()
            .map_err(|source| ArtifactValidationError::InspectRequiredFile {
                file_name: required_file_name.to_owned(),
                source,
            })?;
    if !file_metadata.file_type().is_file() {
        return Err(ArtifactValidationError::RequiredFileIsNotRegular {
            file_name: required_file_name.to_owned(),
        });
    }
    Ok((file, file_metadata))
}

/// A profile size of zero means the size is not pinned, so any size passes.
fn ensure_required_file_size_matches(
    required_file_profile: &RequiredFileProfile,
    actual_size_bytes: u64,
) -> Result<(), ArtifactValidationError> {
    if required_file_profile.size_bytes != 0
        && actual_size_bytes != required_file_profile.size_bytes
    {
        return Err(ArtifactValidationError::RequiredFileSizeMismatch {
            file_name: required_file_profile.file_name.clone(),
            expected_size_bytes: required_file_profile.size_bytes,
            actual_size_bytes,
        });
    }
    Ok(())
}

/// Resolves the path the validator actually opens. Ordinary model directories
/// stay symlink-free, so a symlink anywhere else is rejected; Hugging Face
/// snapshots are the one safe exception because their files intentionally
/// point into the sibling immutable `blobs/` directory, and the snapshot
/// resolver returns none for a symlink it does not recognize.
fn resolve_required_file_open_path(
    model_directory: &Path,
    required_file_path: &Path,
    required_file_name: &str,
    file_metadata: &fs::Metadata,
) -> Result<PathBuf, ArtifactValidationError> {
    if file_metadata.file_type().is_symlink() {
        resolve_hugging_face_snapshot_blob_path(
            model_directory,
            required_file_path,
            required_file_name,
        )?
        .ok_or_else(|| ArtifactValidationError::RequiredFileIsSymlink {
            file_name: required_file_name.to_owned(),
        })
    } else if file_metadata.file_type().is_file() {
        Ok(required_file_path.to_path_buf())
    } else {
        Err(ArtifactValidationError::RequiredFileIsNotRegular {
            file_name: required_file_name.to_owned(),
        })
    }
}

/// Captures the bytes of the small human-readable files (config, tokenizer)
/// that later journeys parse directly, leaving weight descriptors to be read
/// positionally from their file. Anything outside the capture set is skipped;
/// anything inside it that exceeds the capture ceiling is rejected rather
/// than silently buffered.
fn capture_required_file_bytes(
    required_file_profile: &RequiredFileProfile,
    file: &File,
    actual_size_bytes: u64,
) -> Result<Option<Vec<u8>>, ArtifactValidationError> {
    let should_capture_bytes = matches!(
        required_file_profile.file_name.as_str(),
        CONFIG_FILE_NAME
            | TOKENIZER_FILE_NAME
            | TIKTOKEN_MODEL_FILE_NAME
            | TOKENIZER_CONFIG_FILE_NAME
    );
    if !should_capture_bytes {
        return Ok(None);
    }
    if actual_size_bytes > MAXIMUM_CAPTURED_FILE_SIZE_BYTES {
        return Err(ArtifactValidationError::CapturedRequiredFileTooLarge {
            file_name: required_file_profile.file_name.clone(),
            actual_size_bytes,
            maximum_size_bytes: MAXIMUM_CAPTURED_FILE_SIZE_BYTES,
        });
    }
    let captured_bytes = capture_file(file, actual_size_bytes).map_err(|source| {
        ArtifactValidationError::ReadRequiredFileForCapture {
            file_name: required_file_profile.file_name.clone(),
            source,
        }
    })?;
    Ok(Some(captured_bytes))
}

/// Guards the validated descriptor against the checked-symlink race: the file
/// identity observed right after the no-follow open must still match the
/// identity observed after the capture read. A mismatch means the artifact
/// content changed underneath the validator, so the descriptor must not be
/// trusted.
fn ensure_validated_file_identity_unchanged(
    required_file_name: &str,
    final_file_metadata: &fs::Metadata,
    validated_file_metadata: &fs::Metadata,
) -> Result<(), ArtifactValidationError> {
    if validated_artifact::validated_file_identity(final_file_metadata)
        != validated_artifact::validated_file_identity(validated_file_metadata)
    {
        return Err(ArtifactValidationError::ValidatedFileIdentityChanged {
            file_name: required_file_name.to_owned(),
        });
    }
    Ok(())
}

/// Test seam for required-file path validation without exposing retained internal metadata.
#[doc(hidden)]
pub fn validate_required_file_for_tests(
    model_directory: &Path,
    required_file_profile: &RequiredFileProfile,
) -> Result<ValidatedWeightsFile, ArtifactValidationError> {
    validate_required_file(model_directory, required_file_profile)?.into_validated_weights_file()
}

impl RequiredFileProfile {
    /// Integration-test seam for validating a complete required-file profile.
    #[doc(hidden)]
    pub fn validate_all_for_tests(
        model_directory: &Path,
        required_file_profiles: &[Self],
    ) -> Result<(), ArtifactValidationError> {
        // Production keeps descriptor ownership crate-private; tests need only
        // the journey outcome and intentionally discard successful descriptors.
        validate_required_files(model_directory, required_file_profiles).map(drop)
    }
}

fn validate_required_file_relative_path(
    required_file_name: &str,
) -> Result<(), ArtifactValidationError> {
    let required_file_path = Path::new(required_file_name);
    // Profiles describe one file inside the model directory. Reject absolute,
    // parent, current-directory, and platform-prefix components before joining.
    if required_file_name.is_empty()
        || required_file_path.is_absolute()
        || required_file_path
            .components()
            .any(|path_component| !matches!(path_component, Component::Normal(_)))
    {
        return Err(ArtifactValidationError::InvalidProfileFileName {
            file_name: required_file_name.to_owned(),
        });
    }
    Ok(())
}

fn resolve_hugging_face_snapshot_blob_path(
    model_directory: &Path,
    required_file_path: &Path,
    required_file_name: &str,
) -> Result<Option<PathBuf>, ArtifactValidationError> {
    let Some(huggingface_hub_model_directory) = huggingface_hub_cache_directory(model_directory)
    else {
        return Ok(None);
    };

    // Canonicalize both sides before comparison. Path text such as `../` or a
    // nested symlink cannot make an outside target appear to be inside `blobs/`.
    let blob_directory = huggingface_hub_model_directory.join("blobs");
    let blob_directory_metadata = fs::symlink_metadata(&blob_directory).map_err(|source| {
        ArtifactValidationError::InspectRequiredFile {
            file_name: required_file_name.to_owned(),
            source,
        }
    })?;
    if blob_directory_metadata.file_type().is_symlink()
        || !blob_directory_metadata.file_type().is_dir()
    {
        return Err(ArtifactValidationError::RequiredFileIsSymlink {
            file_name: required_file_name.to_owned(),
        });
    }
    let canonical_blob_directory = fs::canonicalize(&blob_directory).map_err(|source| {
        ArtifactValidationError::InspectRequiredFile {
            file_name: required_file_name.to_owned(),
            source,
        }
    })?;
    let canonical_blob_path = fs::canonicalize(required_file_path).map_err(|source| {
        ArtifactValidationError::InspectRequiredFile {
            file_name: required_file_name.to_owned(),
            source,
        }
    })?;
    if canonical_blob_path.starts_with(&canonical_blob_directory) {
        return Ok(Some(canonical_blob_path));
    }

    // Newer Hugging Face hub caches keep large immutable objects once in the hub's
    // shared blob store and link them from each entry's own blob names, so a
    // snapshot file can legitimately resolve past this entry's `blobs/`. Accept
    // that layout only for a blob the snapshot tree record authenticates.
    if let Some(hub_root_directory) = huggingface_hub_model_directory.parent()
        && let Some(verified_shared_blob_path) =
            shared_blob_resolution::resolve_verified_shared_hub_blob_path(
                hub_root_directory,
                model_directory,
                &canonical_blob_path,
                required_file_name,
            )?
    {
        return Ok(Some(verified_shared_blob_path));
    }

    Err(
        ArtifactValidationError::HuggingFaceSnapshotSymlinkEscapesBlobDirectory {
            file_name: required_file_name.to_owned(),
            resolved_target_path: canonical_blob_path,
            expected_blob_directory: canonical_blob_directory,
        },
    )
}

/// Derives the logical model identifier from a Hugging Face snapshot directory
/// or, for standalone local model directories, from the directory leaf name.
pub fn model_id_from_directory(model_directory: &Path) -> String {
    hugging_face_snapshot_model_id(model_directory).unwrap_or_else(|| {
        model_directory
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".to_owned())
    })
}

/// Decodes a Hugging Face hub cache directory name into an `organization/model` ID.
pub fn decode_huggingface_hub_cache_directory_name(directory_name: &str) -> Option<String> {
    let encoded_model_id = directory_name.strip_prefix("models--")?;
    if encoded_model_id.is_empty() {
        return None;
    }
    let mut encoded_model_id_parts = encoded_model_id.splitn(2, "--");
    let organization_name = encoded_model_id_parts.next()?;
    match encoded_model_id_parts.next() {
        Some(repository_name) => Some(format!("{organization_name}/{repository_name}")),
        None => Some(organization_name.to_owned()),
    }
}

pub fn hugging_face_snapshot_model_id(model_directory: &Path) -> Option<String> {
    let huggingface_hub_model_directory = huggingface_hub_cache_directory(model_directory)?;
    let huggingface_hub_directory_name = huggingface_hub_model_directory.file_name()?.to_str()?;
    let hub_repository_id =
        decode_huggingface_hub_cache_directory_name(huggingface_hub_directory_name)?;
    Some(
        hub_repository_id
            .split_once('/')
            .map_or(hub_repository_id.clone(), |(_, model_id)| {
                model_id.to_owned()
            }),
    )
}

fn huggingface_hub_cache_directory(model_directory: &Path) -> Option<&Path> {
    let snapshots_directory = model_directory.parent()?;
    if snapshots_directory
        .file_name()
        .and_then(|name| name.to_str())
        != Some("snapshots")
    {
        return None;
    }
    let huggingface_hub_model_directory = snapshots_directory.parent()?;
    let huggingface_hub_directory_name = huggingface_hub_model_directory.file_name()?.to_str()?;
    decode_huggingface_hub_cache_directory_name(huggingface_hub_directory_name)?;
    Some(huggingface_hub_model_directory)
}

fn open_read_only_without_following_symlinks(file_path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(file_path)
}

fn capture_file(file: &File, size_bytes: u64) -> io::Result<Vec<u8>> {
    let mut capture_buffer = [0_u8; CAPTURE_BUFFER_SIZE_BYTES];
    let captured_size = usize::try_from(size_bytes).map_err(io::Error::other)?;
    let mut captured_bytes = Vec::new();
    captured_bytes
        .try_reserve_exact(captured_size)
        .map_err(io::Error::other)?;
    let mut offset_bytes = 0_u64;

    while offset_bytes < size_bytes {
        let remaining_bytes = size_bytes - offset_bytes;
        let requested_bytes =
            usize::try_from(remaining_bytes.min(CAPTURE_BUFFER_SIZE_BYTES as u64))
                .map_err(io::Error::other)?;
        let bytes_read = file.read_at(&mut capture_buffer[..requested_bytes], offset_bytes)?;
        if bytes_read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "validated file ended before its inspected size",
            ));
        }
        captured_bytes.extend_from_slice(&capture_buffer[..bytes_read]);
        offset_bytes = offset_bytes
            .checked_add(bytes_read as u64)
            .ok_or_else(|| io::Error::other("validated file read offset overflowed"))?;
    }

    Ok(captured_bytes)
}

#[cfg(test)]
#[path = "required_files_tests.rs"]
mod tests;
