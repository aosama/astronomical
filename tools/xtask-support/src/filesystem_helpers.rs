//! Shared filesystem helpers with contextual error messages and atomic writes.

use std::path::Path;

/// Creates `directory_path` and any missing parents, formatting a contextual
/// error string on failure.
pub fn create_directory(directory_path: &Path) -> Result<(), String> {
    std::fs::create_dir_all(directory_path).map_err(|create_error| {
        format!(
            "could not create {}: {create_error}",
            directory_path.display()
        )
    })
}

/// Writes `file_text` to `file_path`, formatting a contextual error string on failure.
pub fn write_text_file(file_path: &Path, file_text: &str) -> Result<(), String> {
    std::fs::write(file_path, file_text)
        .map_err(|write_error| format!("could not write {}: {write_error}", file_path.display()))
}

/// Moves `source_path` to `destination_path`, formatting a contextual error string on failure.
pub fn rename_path(source_path: &Path, destination_path: &Path) -> Result<(), String> {
    std::fs::rename(source_path, destination_path).map_err(|rename_error| {
        format!(
            "could not move {} to {}: {rename_error}",
            source_path.display(),
            destination_path.display()
        )
    })
}

/// Writes `file_bytes` to a sibling `.tmp.<pid>` staging file and atomically
/// renames it onto `destination_path`, removing the staging file on any error
/// so interrupted runs never leave truncated output behind.
pub fn write_bytes_atomically(destination_path: &Path, file_bytes: &[u8]) -> Result<(), String> {
    if let Some(parent_directory) = destination_path.parent()
        && !parent_directory.as_os_str().is_empty()
    {
        create_directory(parent_directory)?;
    }
    let file_name = destination_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| format!("{} has no file name", destination_path.display()))?;
    let staging_path =
        destination_path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    if let Err(write_error) = std::fs::write(&staging_path, file_bytes) {
        let _ = std::fs::remove_file(&staging_path);
        return Err(format!(
            "could not write staging file {}: {write_error}",
            staging_path.display()
        ));
    }
    if let Err(rename_error) = std::fs::rename(&staging_path, destination_path) {
        let _ = std::fs::remove_file(&staging_path);
        return Err(format!(
            "could not move {} to {}: {rename_error}",
            staging_path.display(),
            destination_path.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "filesystem_helpers_tests.rs"]
mod tests;
