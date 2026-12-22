//! Moves local folders or files to the macOS Trash without permanent deletion.
//!
//! Removal goes to the Trash rather than deleting outright so an accidental
//! removal can be undone from Finder until the Trash is emptied. macOS 15 and
//! later ship `/usr/bin/trash`, which moves one or more paths the way Finder
//! does without requiring Automation permission.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use thiserror::Error;

const MACOS_TRASH_COMMAND_PATH: &str = "/usr/bin/trash";

/// Why a path could not be moved to the Trash.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum PathTrashError {
    /// This host has no `/usr/bin/trash` command (introduced in macOS 15).
    #[error("this Mac cannot move folders to the Trash from Astronomical; use Finder instead")]
    Unavailable,
    /// The command ran and refused, could not be started, or left a target behind.
    #[error("the folder could not be moved to the Trash")]
    Failed,
}

/// Moves one or more paths to the macOS Trash.
pub trait PathTrash: Send + Sync {
    /// Whether this host has a working Trash mover available.
    fn is_available(&self) -> bool;

    fn move_to_trash(&self, target_path: &Path) -> Result<(), PathTrashError>;

    /// Moves a batch of paths to the Trash. Implementations that wrap a
    /// multi-argument CLI such as `/usr/bin/trash` override this to avoid
    /// spawning one child process per `.mlmodelc` directory.
    fn move_paths_to_trash(&self, target_paths: &[PathBuf]) -> Result<(), PathTrashError> {
        for target_path in target_paths {
            self.move_to_trash(target_path)?;
        }
        Ok(())
    }
}

/// The macOS `/usr/bin/trash` command.
pub struct MacTrashCommand {
    trash_command_path: PathBuf,
}

impl MacTrashCommand {
    #[must_use]
    pub fn new() -> Self {
        Self::at_path(PathBuf::from(MACOS_TRASH_COMMAND_PATH))
    }

    /// Injects an alternate executable path so unit tests can stand in for
    /// `/usr/bin/trash` without touching the user's real Trash folder.
    #[must_use]
    pub fn at_path(trash_command_path: PathBuf) -> Self {
        Self { trash_command_path }
    }
}

impl Default for MacTrashCommand {
    fn default() -> Self {
        Self::new()
    }
}

impl PathTrash for MacTrashCommand {
    fn is_available(&self) -> bool {
        self.trash_command_path.is_file()
    }

    fn move_to_trash(&self, target_path: &Path) -> Result<(), PathTrashError> {
        self.move_paths_to_trash(&[target_path.to_path_buf()])
    }

    fn move_paths_to_trash(&self, target_paths: &[PathBuf]) -> Result<(), PathTrashError> {
        if target_paths.is_empty() {
            return Ok(());
        }
        if !self.is_available() {
            return Err(PathTrashError::Unavailable);
        }
        let trash_output = Command::new(&self.trash_command_path)
            .args(target_paths)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .map_err(|spawn_error| {
                tracing::warn!(%spawn_error, "the trash command could not be started");
                PathTrashError::Failed
            })?;
        if !trash_output.status.success() {
            tracing::warn!(
                exit_status = %trash_output.status,
                stderr = %String::from_utf8_lossy(&trash_output.stderr).trim(),
                "the trash command refused to move paths to the Trash"
            );
            return Err(PathTrashError::Failed);
        }
        for target_path in target_paths {
            if std::fs::symlink_metadata(target_path).is_ok() {
                tracing::warn!(
                    path = %target_path.display(),
                    "the trash command succeeded but the target path is still present"
                );
                return Err(PathTrashError::Failed);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "macos_trash_tests.rs"]
mod macos_trash_tests;
