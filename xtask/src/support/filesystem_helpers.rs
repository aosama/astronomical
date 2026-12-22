//! Shared filesystem helpers with contextual error messages for `xtask`.

use std::path::Path;

/// Creates `directory_path` and any missing parents, formatting a contextual
/// error string on failure.
pub(crate) fn create_directory(directory_path: &Path) -> Result<(), String> {
    match std::fs::create_dir_all(directory_path) {
        Ok(()) => Ok(()),
        Err(create_error) => Err(format!(
            "could not create {}: {create_error}",
            directory_path.display()
        )),
    }
}

/// Writes `file_text` to `file_path`, formatting a contextual error string on failure.
pub(crate) fn write_text_file(file_path: &Path, file_text: &str) -> Result<(), String> {
    match std::fs::write(file_path, file_text) {
        Ok(()) => Ok(()),
        Err(write_error) => Err(format!(
            "could not write {}: {write_error}",
            file_path.display()
        )),
    }
}

/// Moves `source_path` to `destination_path`, formatting a contextual error string on failure.
pub(crate) fn rename_path(source_path: &Path, destination_path: &Path) -> Result<(), String> {
    match std::fs::rename(source_path, destination_path) {
        Ok(()) => Ok(()),
        Err(rename_error) => Err(format!(
            "could not move {} to {}: {rename_error}",
            source_path.display(),
            destination_path.display()
        )),
    }
}

#[cfg(test)]
#[path = "filesystem_helpers_tests.rs"]
mod tests;
