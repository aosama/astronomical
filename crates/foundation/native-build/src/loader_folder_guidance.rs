//! What to tell the person when MLX links a shared library from a folder the
//! Linux loader does not search.
//!
//! The run path that makes such a library loadable reaches only
//! `runtime-integration`'s own binaries: `cargo:rustc-link-arg` does not
//! propagate to the crates that depend on it, so the daemon and every other
//! program would fail to start. Registering the folder with the loader once
//! (`/etc/ld.so.conf.d` and `ldconfig`) fixes every program at once, which is
//! why it is the advice rather than a launcher that sets `LD_LIBRARY_PATH`
//! around each binary. Folders the loader's configuration already lists get
//! no warning, so the advice disappears once it has been followed.
//!
//! Composed as pure functions over the configuration files' text, so the
//! rules are tested on any machine; [`crate::native_linking`] reads the files.

use std::path::{Path, PathBuf};

/// The loader's main configuration file.
pub const LOADER_CONFIGURATION_FILE: &str = "/etc/ld.so.conf";

/// The folder of drop-in files the main file includes on every common
/// distribution, and where the advice asks the person to add one.
pub const LOADER_CONFIGURATION_FOLDER: &str = "/etc/ld.so.conf.d";

/// The folders the loader configuration lists: one absolute path a line,
/// with `#` starting a comment. `include` lines are skipped because the
/// caller reads the drop-in folder itself.
pub fn configured_loader_folders(loader_configuration_texts: &[String]) -> Vec<PathBuf> {
    let mut loader_folders = Vec::new();
    for loader_configuration_text in loader_configuration_texts {
        for configuration_line in loader_configuration_text.lines() {
            let folder_text = configuration_line
                .split('#')
                .next()
                .unwrap_or_default()
                .trim()
                .trim_end_matches('/');
            if folder_text.starts_with('/') {
                loader_folders.push(PathBuf::from(folder_text));
            }
        }
    }
    loader_folders
}

/// One warning for each run-path folder the loader configuration does not
/// list, naming the folder and the one-time step that registers it.
pub fn unregistered_folder_warnings(
    run_path_directories: &[PathBuf],
    configured_loader_folders: &[PathBuf],
) -> Vec<String> {
    let mut folder_warnings = Vec::new();
    for run_path_directory in run_path_directories {
        if !configured_loader_folders.contains(run_path_directory) {
            folder_warnings.push(unregistered_folder_warning(run_path_directory));
        }
    }
    folder_warnings
}

fn unregistered_folder_warning(run_path_directory: &Path) -> String {
    format!(
        "MLX links a shared library from {folder}, which the loader does not search; only runtime-integration's own programs can find it. \
         So the daemon and every other program can, register the folder once: \
         echo {folder} | sudo tee -a {LOADER_CONFIGURATION_FOLDER}/astronomical.conf && sudo ldconfig",
        folder = run_path_directory.display()
    )
}

#[cfg(test)]
mod tests;
