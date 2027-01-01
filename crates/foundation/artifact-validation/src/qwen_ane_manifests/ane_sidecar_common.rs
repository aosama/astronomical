//! Shared validation and payload-sizing helpers for portable Qwen3.5 / Qwen4
//! Apple Neural Engine sidecar manifests (`astronomical-ane-vision.json`,
//! `astronomical-ane-prefill.json`).

use std::fs;
use std::path::{Component, Path};

use sha2::{Digest, Sha256};

/// Verifies that `file_name` is a single relative path component (no slashes,
/// `..`, or drive prefixes) so sidecar manifests stay portable across machines.
pub(super) fn is_single_segment_relative_name(file_name: &str) -> bool {
    let mut components = Path::new(file_name).components();
    matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None) if !file_name.is_empty()
    )
}

/// Sums regular-file payload bytes recursively under `root`.
pub(super) fn directory_payload_bytes(root: &Path) -> Result<u64, std::io::Error> {
    let mut total_bytes = 0_u64;
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                pending.push(path);
            } else if file_type.is_file() {
                total_bytes = total_bytes.saturating_add(fs::metadata(&path)?.len());
            }
        }
    }
    Ok(total_bytes)
}

/// Computes a lowercase SHA-256 hex digest of `bytes`.
pub(super) fn sha256_lowercase_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    lowercase_hex::encode_lowercase_hex(&digest)
}

/// Reads an optional sidecar JSON manifest from `model_directory`, returning
/// `Ok(None)` when absent or `Ok(Some((bytes, sha256_hex)))` when present.
pub(super) fn read_optional_sidecar_manifest_bytes(
    model_directory: &Path,
    manifest_file_name: &str,
) -> Result<Option<(Vec<u8>, String)>, std::io::Error> {
    let manifest_path = model_directory.join(manifest_file_name);
    if !manifest_path.exists() {
        return Ok(None);
    }
    let manifest_bytes = fs::read(&manifest_path)?;
    let manifest_sha256 = sha256_lowercase_hex(&manifest_bytes);
    Ok(Some((manifest_bytes, manifest_sha256)))
}

/// Formats `<base_revision>-<tag>-<12hex>` so `astro_ssd_prompt_cache` keys
/// stay isolated when ANE sidecar artifacts change.
pub(super) fn revision_with_sidecar_tag(
    base_revision: &str,
    tag: &str,
    manifest_sha256: &str,
) -> String {
    let short_digest = manifest_sha256.get(..12).unwrap_or(manifest_sha256);
    format!("{base_revision}-{tag}-{short_digest}")
}

/// Returns `true` when either the portable `.mlpackage` or optional
/// host-compiled `.mlmodelc` directory is present inside `model_directory`.
pub(super) fn has_sidecar_bundle_directory(
    model_directory: &Path,
    package_file: &str,
    compiled_package_file: Option<&str>,
) -> bool {
    model_directory.join(package_file).is_dir()
        || compiled_package_file
            .is_some_and(|compiled_file| model_directory.join(compiled_file).is_dir())
}

/// Picks the on-disk bundle directory whose payload size represents this
/// sidecar (preferring the portable `.mlpackage` when present).
pub(super) fn resolve_sidecar_bundle_path(
    model_directory: &Path,
    package_file: &str,
    compiled_package_file: Option<&str>,
) -> std::path::PathBuf {
    let package_path = model_directory.join(package_file);
    if package_path.is_dir() {
        package_path
    } else {
        model_directory.join(compiled_package_file.unwrap_or(package_file))
    }
}
