//! Starts and ends one run: a clone of the clean base, booted headless.

use super::explained_failure::explain_failure;
use super::run_folder::{CLEAN_BASE_VM_NAME, RunFolder, connection_file_text};
use super::vnc_connection::{VncConnection, connection_from_tart_output};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// A clone boots to its VNC server in about ten seconds; a minute means
/// something is wrong.
const VNC_WAIT_LIMIT: Duration = Duration::from_secs(90);
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
/// How long a clone usually takes to print its VNC address, measured on
/// 2026-12-01; only the progress estimate uses it.
const USUAL_BOOT_SECONDS: u64 = 12;

/// Clones the clean base into the run and boots it. A local `tart clone` is a
/// copy-on-write APFS clone: instant and almost free on disk (`--stacked`
/// needs a registry image in Tart 2.42).
pub(crate) fn start_run(run_folder: &RunFolder, run_name: &str) -> Result<VncConnection, String> {
    run_tart(&["clone", CLEAN_BASE_VM_NAME, run_name])?;
    boot_headless(run_folder, run_name)
}

/// Boots a VM without a window and waits for its VNC server. Used directly
/// only to rebuild the clean base, which is never cloned onto itself.
/// `--no-graphics` matters: without it Tart opens the Screen Sharing app on
/// the person's own screen.
pub(crate) fn boot_headless(
    run_folder: &RunFolder,
    vm_name: &str,
) -> Result<VncConnection, String> {
    explain_failure(
        fs::create_dir_all(&run_folder.folder_path),
        &format!("cannot create {}", run_folder.folder_path.display()),
    )?;
    let tart_log = explain_failure(
        File::create(run_folder.tart_log_path()),
        "cannot create the Tart log",
    )?;
    let tart_log_for_errors = explain_failure(tart_log.try_clone(), "cannot share the Tart log")?;
    // Its own process group keeps the VM running after this command returns
    // and after the shell that started it exits.
    let tart_run = Command::new("tart")
        .args(["run", vm_name, "--vnc-experimental", "--no-graphics"])
        .stdin(Stdio::null())
        .stdout(tart_log)
        .stderr(tart_log_for_errors)
        .process_group(0)
        .spawn();
    explain_failure(tart_run, "cannot start `tart run`")?;
    let connection = wait_for_vnc_connection(run_folder)?;
    save_connection(run_folder, &connection)?;
    Ok(connection)
}

fn wait_for_vnc_connection(run_folder: &RunFolder) -> Result<VncConnection, String> {
    let started_at = Instant::now();
    let mut last_report_at = started_at;
    loop {
        let tart_output = fs::read_to_string(run_folder.tart_log_path()).unwrap_or_default();
        if let Some(connection) = connection_from_tart_output(&tart_output) {
            return Ok(connection);
        }
        let waited = started_at.elapsed();
        if waited > VNC_WAIT_LIMIT {
            return Err(format!(
                "the VM printed no VNC address within {} s; see {}",
                VNC_WAIT_LIMIT.as_secs(),
                run_folder.tart_log_path().display()
            ));
        }
        if last_report_at.elapsed() >= PROGRESS_INTERVAL {
            last_report_at = Instant::now();
            let percent = (waited.as_secs_f64() / USUAL_BOOT_SECONDS as f64 * 100.0).min(99.0);
            println!(
                "[fresh-mac] booting elapsed_seconds={} progress_estimate={percent:.0}% eta_seconds={}",
                waited.as_secs(),
                USUAL_BOOT_SECONDS.saturating_sub(waited.as_secs())
            );
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn save_connection(run_folder: &RunFolder, connection: &VncConnection) -> Result<(), String> {
    let opened_file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(run_folder.connection_path());
    let mut connection_file = explain_failure(opened_file, "cannot save the VNC connection")?;
    explain_failure(
        connection_file.write_all(connection_file_text(connection).as_bytes()),
        "cannot save the VNC connection",
    )
}

/// Shuts the run's VM down and deletes it. The screenshots stay in the run
/// folder; the connection file goes, since its password is dead anyway.
pub(crate) fn stop_run(run_folder: &RunFolder, run_name: &str) -> Result<(), String> {
    // A VM that is already stopped answers `tart stop` with an error; the
    // delete that follows is what must work.
    let _ = run_tart(&["stop", run_name, "--timeout", "30"]);
    run_tart(&["delete", run_name])?;
    let _ = fs::remove_file(run_folder.connection_path());
    Ok(())
}

fn run_tart(tart_arguments: &[&str]) -> Result<(), String> {
    let tart_output = explain_failure(
        Command::new("tart").args(tart_arguments).output(),
        "cannot run tart (install it with `brew install openai/tools/tart`)",
    )?;
    if tart_output.status.success() {
        return Ok(());
    }
    Err(format!(
        "`tart {}` failed: {}",
        tart_arguments.join(" "),
        String::from_utf8_lossy(&tart_output.stderr).trim()
    ))
}
