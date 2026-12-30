//! Registers the Development bundle just built as the handler for
//! `astronomical-dev://`.
//!
//! Every checkout's Development app declares the same scheme, and macOS sends
//! the link to whichever bundle registered most recently. That can be another
//! checkout's build. `app dev` registers the finished bundle after the swap,
//! so the link means the build it just opened. Stable and the App Store build
//! never call this: their schemes are different, and a release must not take
//! the Development link.

use std::path::Path;
// The helpers below serve only `app_development_link_tests`, which run on
// macOS alone: Launch Services exists nowhere else. Gating them on the test
// build only would leave them dead in Linux test builds, which deny warnings.
#[cfg(all(test, target_os = "macos"))]
use std::path::PathBuf;
use std::process::Command;

use super::dev_pipeline::DevPipelinePaths;
use super::tool_command::run_quiet_tool;

/// Launch Services' registrar. A fixed system path, not a machine layout.
const LAUNCH_SERVICES_REGISTER: &str = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister";

#[cfg(all(test, target_os = "macos"))]
const HANDLER_QUERY: &str = r#"import AppKit
let url = URL(string: "astronomical-dev://chat")!
if let app = NSWorkspace.shared.urlForApplication(toOpen: url) {
  print(app.path)
} else {
  fputs("no astronomical-dev handler\n", stderr)
  exit(1)
}
"#;

/// Registers `pipeline_paths.bundle_path`, the finished bundle, and prints
/// that path. The staging path is not registered.
pub(crate) fn register_finished_development_bundle(
    pipeline_paths: &DevPipelinePaths,
) -> Result<String, String> {
    force_register_bundle(&pipeline_paths.bundle_path)?;
    let registered_line = format!(
        "[app-dev] registered {} as the handler for astronomical-dev://",
        pipeline_paths.bundle_path.display()
    );
    println!("{registered_line}");
    Ok(registered_line)
}

fn force_register_bundle(bundle_path: &Path) -> Result<(), String> {
    run_quiet_tool(
        Command::new(LAUNCH_SERVICES_REGISTER)
            .arg("-f")
            .arg(bundle_path),
    )?;
    Ok(())
}

/// Removes one bundle from the Launch Services database. The running
/// Development app is not passed here: the registration check only forgets
/// the temporary bundles it created.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn unregister_bundle(bundle_path: &Path) -> Result<(), String> {
    run_quiet_tool(
        Command::new(LAUNCH_SERVICES_REGISTER)
            .arg("-u")
            .arg(bundle_path),
    )?;
    Ok(())
}

/// The bundle Launch Services currently opens for `astronomical-dev://`.
/// A running copy of the same bundle id can outrank a fresh registration, so
/// the registration check reads the database directly.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn development_link_handler_path() -> Result<PathBuf, String> {
    let handler_path = run_quiet_tool(Command::new("swift").args(["-e", HANDLER_QUERY]))?;
    Ok(PathBuf::from(handler_path))
}

/// The bundle most recently registered as claiming `astronomical-dev`.
/// Launch Services records that registration even when a running copy keeps
/// the open-this-link choice until it exits. Passing `Bundle` limits the dump
/// to the bundle table (halving runtime vs. dumping every LS table).
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn most_recently_registered_development_bundle() -> Result<PathBuf, String> {
    let database_dump =
        run_quiet_tool(Command::new(LAUNCH_SERVICES_REGISTER).args(["-dump", "Bundle"]))?;
    newest_registered_scheme_bundle(&database_dump, "astronomical-dev")
        .ok_or_else(|| "Launch Services has no registered astronomical-dev bundle".to_owned())
}

#[cfg(all(test, target_os = "macos"))]
fn newest_registered_scheme_bundle(database_dump: &str, scheme: &str) -> Option<PathBuf> {
    let mut newest_posix_seconds = 0_i64;
    let mut newest_bundle: Option<PathBuf> = None;
    let mut block_path: Option<String> = None;
    let mut block_posix_seconds: Option<i64> = None;
    let mut block_claims_scheme = false;
    for dump_line in database_dump.lines() {
        if dump_line.trim_start().starts_with("---") {
            remember_newest_claim(
                &mut newest_posix_seconds,
                &mut newest_bundle,
                &block_path,
                block_posix_seconds,
                block_claims_scheme,
            );
            block_path = None;
            block_posix_seconds = None;
            block_claims_scheme = false;
            continue;
        }
        read_registration_field(
            dump_line,
            scheme,
            &mut block_path,
            &mut block_posix_seconds,
            &mut block_claims_scheme,
        );
    }
    remember_newest_claim(
        &mut newest_posix_seconds,
        &mut newest_bundle,
        &block_path,
        block_posix_seconds,
        block_claims_scheme,
    );
    newest_bundle
}

#[cfg(all(test, target_os = "macos"))]
fn remember_newest_claim(
    newest_posix_seconds: &mut i64,
    newest_bundle: &mut Option<PathBuf>,
    block_path: &Option<String>,
    block_posix_seconds: Option<i64>,
    block_claims_scheme: bool,
) {
    let Some(block_path) = block_path else {
        return;
    };
    let Some(block_posix_seconds) = block_posix_seconds else {
        return;
    };
    if !block_claims_scheme || block_posix_seconds < *newest_posix_seconds {
        return;
    }
    *newest_posix_seconds = block_posix_seconds;
    *newest_bundle = Some(PathBuf::from(block_path));
}

#[cfg(all(test, target_os = "macos"))]
fn read_registration_field(
    dump_line: &str,
    scheme: &str,
    block_path: &mut Option<String>,
    block_posix_seconds: &mut Option<i64>,
    block_claims_scheme: &mut bool,
) {
    let trimmed = dump_line.trim();
    if let Some(path_field) = trimmed.strip_prefix("path:") {
        *block_path = Some(bundle_path_from_dump_field(path_field));
    } else if let Some(date_field) = trimmed.strip_prefix("reg date:") {
        *block_posix_seconds = posix_seconds(date_field);
    } else if trimmed.starts_with("claimed schemes:") {
        *block_claims_scheme = claimed_scheme_line_names(trimmed, scheme);
    }
}

#[cfg(all(test, target_os = "macos"))]
fn bundle_path_from_dump_field(path_field: &str) -> String {
    let trimmed = path_field.trim();
    match trimmed.rsplit_once(" (") {
        Some((bundle_path, _record_id)) => bundle_path.to_owned(),
        None => trimmed.to_owned(),
    }
}

#[cfg(all(test, target_os = "macos"))]
fn posix_seconds(date_field: &str) -> Option<i64> {
    let after_marker = date_field.split("POSIX ").nth(1)?;
    let seconds_text = after_marker.split(',').next()?.trim();
    seconds_text.parse().ok()
}

#[cfg(all(test, target_os = "macos"))]
fn claimed_scheme_line_names(claimed_line: &str, scheme: &str) -> bool {
    let scheme_token = format!("{scheme}:");
    claimed_line
        .split_whitespace()
        .any(|token| token == scheme_token)
}
