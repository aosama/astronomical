//! Sends actions to a run's screen with vncdotool, and captures it.

use super::explained_failure::explain_failure;
use super::run_folder::{RunFolder, connection_from_file_text};
use super::vnc_connection::VncConnection;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

/// The half-size copy is what an agent reads: 1024 pixels wide, the VM's
/// screen in points, so a point read from it is a point `click` accepts.
const HALF_SIZE_WIDTH_PIXELS: &str = "1024";
const WAIT_REPORT_INTERVAL: Duration = Duration::from_secs(5);

/// The connection `start` saved for this run.
pub(crate) fn load_connection(run_folder: &RunFolder) -> Result<VncConnection, String> {
    let connection_text = explain_failure(
        fs::read_to_string(run_folder.connection_path()),
        "this run has no VNC connection; start it with `cargo xtask fresh-mac start RUN`",
    )?;
    match connection_from_file_text(&connection_text) {
        Some(connection) => Ok(connection),
        None => Err(format!(
            "{} is damaged; stop and start the run again",
            run_folder.connection_path().display()
        )),
    }
}

/// Runs vncdotool actions on one connection; nothing to do is not an error.
pub(crate) fn run_actions(connection: &VncConnection, actions: &[String]) -> Result<(), String> {
    if actions.is_empty() {
        return Ok(());
    }
    // The password goes on vncdotool's command line, which other users of this
    // Mac could read with `ps` for the second it runs. It is good for one boot
    // of a VM that listens on loopback only, which bounds the exposure.
    let vncdotool_output = explain_failure(
        Command::new(vncdotool_path())
            .args([
                "-s",
                &connection.vncdotool_server(),
                "-p",
                &connection.password,
            ])
            .args(actions)
            .output(),
        "cannot run vncdotool (install it with `uv tool install vncdotool`)",
    )?;
    if vncdotool_output.status.success() {
        return Ok(());
    }
    Err(format!(
        "vncdotool failed (is the run still booted?): {}",
        last_meaningful_line(&String::from_utf8_lossy(&vncdotool_output.stderr))
    ))
}

/// Captures the screen into `screen_path`, on a connection of its own.
pub(crate) fn capture_screen(connection: &VncConnection, screen_path: &Path) -> Result<(), String> {
    run_actions(
        connection,
        &["capture".to_owned(), screen_path.display().to_string()],
    )
}

/// Waits with no VNC connection open, saying how long is left every five
/// seconds. A wait is not a vncdotool `pause`: a connection held idle for a
/// minute was dropped by the VM's VNC server on 2026-12-01, losing the
/// capture that should have followed.
pub(crate) fn wait_before_looking(wait_seconds: f64) {
    let wait = Duration::from_secs_f64(wait_seconds);
    let started_at = Instant::now();
    loop {
        let waited = started_at.elapsed();
        if waited >= wait {
            return;
        }
        let remaining = wait - waited;
        if wait >= WAIT_REPORT_INTERVAL * 2 && waited >= WAIT_REPORT_INTERVAL {
            println!(
                "[fresh-mac] waiting progress={:.0}% elapsed_seconds={} eta_seconds={}",
                waited.as_secs_f64() / wait.as_secs_f64() * 100.0,
                waited.as_secs(),
                remaining.as_secs()
            );
        }
        std::thread::sleep(remaining.min(WAIT_REPORT_INTERVAL));
    }
}

/// Saves the half-size copy beside the full capture.
pub(crate) fn make_half_size_copy(
    full_size_path: &Path,
    half_size_path: &Path,
) -> Result<(), String> {
    let sips_output = explain_failure(
        Command::new("sips")
            .args(["-Z", HALF_SIZE_WIDTH_PIXELS])
            .arg(full_size_path)
            .arg("--out")
            .arg(half_size_path)
            .output(),
        "cannot run sips",
    )?;
    if sips_output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "sips could not shrink {}",
            full_size_path.display()
        ))
    }
}

/// vncdotool installed by `uv tool install` lands in ~/.local/bin, which a
/// non-login shell may not have on its PATH.
fn vncdotool_path() -> PathBuf {
    let on_path = PathBuf::from("vncdotool");
    let Some(home_folder) = std::env::var_os("HOME") else {
        return on_path;
    };
    let user_tool = Path::new(&home_folder).join(".local/bin/vncdotool");
    if user_tool.exists() {
        user_tool
    } else {
        on_path
    }
}

/// vncdotool prints a deprecation warning from its encryption library before
/// any real error, so the last non-empty line is the one worth showing.
fn last_meaningful_line(error_output: &str) -> &str {
    let mut last_line = "";
    for output_line in error_output.lines() {
        if !output_line.trim().is_empty() {
            last_line = output_line.trim();
        }
    }
    last_line
}

#[cfg(test)]
#[path = "vnc_driver_tests.rs"]
mod vnc_driver_tests;
