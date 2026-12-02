//! `cargo xtask fresh-mac <action> RUN ...` — drives a throwaway macOS virtual
//! machine so an agent can go through Astronomical's first-install journey
//! the way a new customer does, and look for defects and rough edges.
//!
//! Every run is a clone of one clean base VM (`fresh-mac-golden`), a Mac
//! that has been through Setup Assistant and nothing else. The agent sees the
//! VM's screen through captures and acts on it through VNC; nothing of
//! Astronomical's tooling is installed in the guest, so it stays a customer's
//! Mac. The `fresh_mac_journey` skill says how to use it and what to look for.

#[path = "fresh_mac/account_file.rs"]
mod account_file;
#[path = "fresh_mac/explained_failure.rs"]
mod explained_failure;
#[path = "fresh_mac/fresh_mac_command.rs"]
mod fresh_mac_command;
#[path = "fresh_mac/run_folder.rs"]
mod run_folder;
#[path = "fresh_mac/vm_lifecycle.rs"]
mod vm_lifecycle;
#[path = "fresh_mac/vnc_actions.rs"]
mod vnc_actions;
#[path = "fresh_mac/vnc_connection.rs"]
mod vnc_connection;
#[path = "fresh_mac/vnc_driver.rs"]
mod vnc_driver;

use fresh_mac_command::{FreshMacAction, FreshMacCommand, ScreenRequest, parse_fresh_mac_command};
use run_folder::{CLEAN_BASE_VM_NAME, RunFolder, check_name_shape, check_run_name};
use std::path::{Path, PathBuf};

pub(crate) fn run(repository_root: &Path, command_arguments: &[String]) -> Result<(), String> {
    let command = parse_fresh_mac_command(command_arguments)?;
    check_name_for_action(&command)?;
    let run_folder = RunFolder::for_run(repository_root, &command.run_name);
    match &command.action {
        FreshMacAction::Start | FreshMacAction::BootBase => start(&run_folder, &command),
        FreshMacAction::Stop => {
            vm_lifecycle::stop_run(&run_folder, &command.run_name)?;
            println!(
                "[fresh-mac] run={} status=deleted screens_kept_in={}",
                command.run_name,
                run_folder.folder_path.join("screens").display()
            );
            Ok(())
        }
        _ => act_on_screen(&run_folder, &command),
    }
}

/// Cloning and deleting refuse the clean base; booting it is only for
/// rebuilding it; screen actions work on either.
fn check_name_for_action(command: &FreshMacCommand) -> Result<(), String> {
    match command.action {
        FreshMacAction::Start | FreshMacAction::Stop => check_run_name(&command.run_name),
        FreshMacAction::BootBase if command.run_name != CLEAN_BASE_VM_NAME => Err(format!(
            "boot-base boots only {CLEAN_BASE_VM_NAME}; journeys use `start RUN`"
        )),
        _ => check_name_shape(&command.run_name),
    }
}

fn start(run_folder: &RunFolder, command: &FreshMacCommand) -> Result<(), String> {
    let connection = if command.action == FreshMacAction::BootBase {
        vm_lifecycle::boot_headless(run_folder, &command.run_name)?
    } else {
        vm_lifecycle::start_run(run_folder, &command.run_name)?
    };
    println!(
        "[fresh-mac] run={} status=running vnc_port={} (the desktop appears about 25 s after boot)",
        command.run_name, connection.port
    );
    match &command.screen_request {
        Some(screen_request) => capture_only(run_folder, screen_request),
        None => Ok(()),
    }
}

fn capture_only(run_folder: &RunFolder, screen_request: &ScreenRequest) -> Result<(), String> {
    let connection = vnc_driver::load_connection(run_folder)?;
    perform(run_folder, &connection, &[], Some(screen_request))
}

fn act_on_screen(run_folder: &RunFolder, command: &FreshMacCommand) -> Result<(), String> {
    let connection = vnc_driver::load_connection(run_folder)?;
    let actions = actions_for(&command.action)?;
    perform(
        run_folder,
        &connection,
        &actions,
        command.screen_request.as_ref(),
    )?;
    if let Some(wait_seconds) = command.wait_seconds_without_capture {
        vnc_driver::wait_before_looking(wait_seconds);
    }
    Ok(())
}

fn actions_for(action: &FreshMacAction) -> Result<Vec<String>, String> {
    Ok(match action {
        FreshMacAction::Click { point, click_kind } => {
            vnc_actions::click_actions(*point, *click_kind)
        }
        FreshMacAction::Drag { from, to } => vnc_actions::drag_actions(*from, *to),
        FreshMacAction::Type { text } => vnc_actions::typing_actions(text),
        FreshMacAction::TypeSecret { account_key } => {
            let secret_value = account_file::read_account_value(&home_folder()?, account_key)?;
            vnc_actions::typing_actions(&secret_value)
        }
        FreshMacAction::Key { key_names } => vnc_actions::key_actions(key_names),
        FreshMacAction::Screen
        | FreshMacAction::Start
        | FreshMacAction::BootBase
        | FreshMacAction::Stop => Vec::new(),
    })
}

fn perform(
    run_folder: &RunFolder,
    connection: &vnc_connection::VncConnection,
    actions: &[String],
    screen_request: Option<&ScreenRequest>,
) -> Result<(), String> {
    vnc_driver::run_actions(connection, actions)?;
    let Some(screen_request) = screen_request else {
        return Ok(());
    };
    let (full_size_path, half_size_path) = run_folder.screen_paths(&screen_request.screen_name);
    if let Some(screens_folder) = full_size_path.parent() {
        explained_failure::explain_failure(
            std::fs::create_dir_all(screens_folder),
            "cannot create the screens folder",
        )?;
    }
    vnc_driver::wait_before_looking(screen_request.settle_seconds);
    vnc_driver::capture_screen(connection, &full_size_path)?;
    vnc_driver::make_half_size_copy(&full_size_path, &half_size_path)?;
    println!("[fresh-mac] screen={}", half_size_path.display());
    Ok(())
}

fn home_folder() -> Result<PathBuf, String> {
    match std::env::var_os("HOME") {
        Some(home_folder) => Ok(PathBuf::from(home_folder)),
        None => Err("HOME is not set, so the fresh Mac account file cannot be found".to_owned()),
    }
}
