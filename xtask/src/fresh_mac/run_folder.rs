//! Where one run keeps its files: Tart's log, the VNC connection and the
//! screenshots, under `target/fresh-mac/<run>/`, which git ignores. The
//! screenshots stay there as the run's evidence after the VM is deleted.

use super::vnc_connection::VncConnection;
use std::path::{Path, PathBuf};

/// The clean base every run is cloned from. It is set up once by hand (the
/// skill says how) and must never be run or deleted by a journey.
pub(crate) const CLEAN_BASE_VM_NAME: &str = "fresh-mac-golden";

pub(crate) struct RunFolder {
    pub(crate) folder_path: PathBuf,
}

impl RunFolder {
    pub(crate) fn for_run(repository_root: &Path, run_name: &str) -> Self {
        Self {
            folder_path: repository_root
                .join("target")
                .join("fresh-mac")
                .join(run_name),
        }
    }

    pub(crate) fn tart_log_path(&self) -> PathBuf {
        self.folder_path.join("tart-run.log")
    }

    pub(crate) fn connection_path(&self) -> PathBuf {
        self.folder_path.join("vnc-connection")
    }

    /// The full-size capture and the half-size copy an agent reads.
    pub(crate) fn screen_paths(&self, screen_name: &str) -> (PathBuf, PathBuf) {
        let screens_folder = self.folder_path.join("screens");
        (
            screens_folder.join(format!("{screen_name}-full.png")),
            screens_folder.join(format!("{screen_name}.png")),
        )
    }
}

/// A run that is cloned and deleted is named so it is plainly a throwaway,
/// and never the clean base's own name.
pub(crate) fn check_run_name(run_name: &str) -> Result<(), String> {
    if run_name == CLEAN_BASE_VM_NAME {
        return Err(format!(
            "{CLEAN_BASE_VM_NAME} is the clean base; journeys run in a clone of it, never in it"
        ));
    }
    check_name_shape(run_name)
}

/// Any VM `fresh-mac` drives, the clean base included while it is rebuilt:
/// letters, digits and dashes, so the name is safe as a folder name.
pub(crate) fn check_name_shape(run_name: &str) -> Result<(), String> {
    let is_plain_name = !run_name.is_empty()
        && run_name.len() <= 64
        && run_name.chars().all(is_run_name_character)
        && !run_name.starts_with('-');
    if is_plain_name {
        Ok(())
    } else {
        Err(format!(
            "a run name is letters, digits and dashes, not {run_name:?}"
        ))
    }
}

fn is_run_name_character(name_character: char) -> bool {
    name_character.is_ascii_alphanumeric() || name_character == '-'
}

/// The connection file holds `host port password` on one line, readable only
/// by this user.
pub(crate) fn connection_file_text(connection: &VncConnection) -> String {
    format!(
        "{} {} {}\n",
        connection.host, connection.port, connection.password
    )
}

pub(crate) fn connection_from_file_text(connection_text: &str) -> Option<VncConnection> {
    let mut fields = connection_text.split_whitespace();
    let (Some(host), Some(port_text), Some(password), None) =
        (fields.next(), fields.next(), fields.next(), fields.next())
    else {
        return None;
    };
    Some(VncConnection {
        host: host.to_owned(),
        port: port_text.parse().ok()?,
        password: password.to_owned(),
    })
}

#[cfg(test)]
#[path = "run_folder_tests.rs"]
mod run_folder_tests;
