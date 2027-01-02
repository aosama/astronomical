//! `cargo xtask app-store-packaging-changed PREVIOUS_TAG` — decides whether a
//! release changes any input that can affect the Mac App Store bundle check
//! in the Sparkle release procedure.
//!
//! Building the App Store bundle takes ~1.5 minutes of separate release
//! compilation and signing. Pure catalog, documentation, or inference-kernel
//! releases leave every App Store packaging, sandbox, Swift, config, and
//! daemon surface identical to `PREVIOUS_TAG`, which already passed the check.
//! Version-only bumps to `Cargo.toml` and `Cargo.lock` are ignored; any other
//! manifest, lockfile, native pin, daemon, config, app, or bundler edit forces
//! the check (`APP_STORE_PACKAGING_UNCHANGED=1`).

use std::path::Path;

use crate::model_loading_changed::{
    changed_paths_between, git_file_at_revision, log_watched_paths, parse_single_tag_argument,
    workspace_manifest_changed_only_version,
};
use crate::version_only_bump::is_lockfile_version_only_diff;

const STATUS_PREFIX: &str = "[app-store-packaging-changed]";
const WORKSPACE_MANIFEST_PATH: &str = "Cargo.toml";
const WORKSPACE_LOCKFILE_PATH: &str = "Cargo.lock";

/// Paths whose change can affect the Mac App Store bundle's compilation,
/// sandbox entitlements, `app-store-state-root` feature, Swift products,
/// icon/plist rendering, or bundle validation.
pub(crate) const APP_STORE_PACKAGING_WATCHED_PATHS: &[&str] = &[
    WORKSPACE_MANIFEST_PATH,
    WORKSPACE_LOCKFILE_PATH,
    "apps/astronomical-menu",
    "apps/thin-talk",
    "apps/daemon",
    "apps/daemon-http",
    "apps/daemon-observatory",
    "apps/daemon-supervisor",
    "crates/foundation/config",
    "tools/xtask-app/src/app_bundle",
    "scripts/internal/render-macos-app-icon",
    "third-party/pins",
    "third-party/patches",
    "third-party/native-dependency-manifest.cmake",
];

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let previous_tag = parse_previous_tag(arguments)?;
    let watched_paths = watched_path_list();
    log_watched_paths(STATUS_PREFIX, previous_tag, &watched_paths);
    let changed_watched_paths =
        changed_paths_between(repository_root, previous_tag, &watched_paths, STATUS_PREFIX)?;
    let bump_files_are_version_only = only_version_bump_files_changed(&changed_watched_paths)
        && manifest_and_lockfile_changed_only_version(
            repository_root,
            previous_tag,
            &changed_watched_paths,
        );
    let unchanged_flag = u8::from(packaging_inputs_changed(
        &changed_watched_paths,
        bump_files_are_version_only,
    ));
    if bump_files_are_version_only {
        println!("{STATUS_PREFIX} note=ignored-version-only-manifest-or-lockfile-bump");
    }
    println!("APP_STORE_PACKAGING_UNCHANGED={unchanged_flag}");
    Ok(())
}

/// Exactly one argument, the tag of the previous release.
pub(crate) fn parse_previous_tag(arguments: &[String]) -> Result<&str, String> {
    parse_single_tag_argument(arguments, STATUS_PREFIX, "app-store-packaging-changed")
}

/// True when any watched App Store packaging input changed beyond a workspace
/// version-only bump in `Cargo.toml` / `Cargo.lock`.
pub(crate) fn packaging_inputs_changed(
    changed_watched_paths: &[String],
    bump_files_are_version_only: bool,
) -> bool {
    if changed_watched_paths.is_empty() {
        return false;
    }
    !(only_version_bump_files_changed(changed_watched_paths) && bump_files_are_version_only)
}

fn watched_path_list() -> Vec<String> {
    let mut watched_paths = Vec::with_capacity(APP_STORE_PACKAGING_WATCHED_PATHS.len());
    for watched_path in APP_STORE_PACKAGING_WATCHED_PATHS {
        watched_paths.push((*watched_path).to_owned());
    }
    watched_paths
}

fn only_version_bump_files_changed(changed_watched_paths: &[String]) -> bool {
    if changed_watched_paths.is_empty() {
        return false;
    }
    for changed_path in changed_watched_paths {
        let is_bump_file =
            changed_path == WORKSPACE_MANIFEST_PATH || changed_path == WORKSPACE_LOCKFILE_PATH;
        if !is_bump_file {
            return false;
        }
    }
    true
}

fn manifest_and_lockfile_changed_only_version(
    repository_root: &Path,
    previous_tag: &str,
    changed_watched_paths: &[String],
) -> bool {
    let manifest_changed = contains_path(changed_watched_paths, WORKSPACE_MANIFEST_PATH);
    let lockfile_changed = contains_path(changed_watched_paths, WORKSPACE_LOCKFILE_PATH);
    if manifest_changed && !workspace_manifest_changed_only_version(repository_root, previous_tag) {
        return false;
    }
    if lockfile_changed && !workspace_lockfile_changed_only_version(repository_root, previous_tag) {
        return false;
    }
    true
}

fn workspace_lockfile_changed_only_version(repository_root: &Path, previous_tag: &str) -> bool {
    let (Some(base_manifest), Some(head_manifest), Some(base_lockfile), Some(head_lockfile)) = (
        git_file_at_revision(repository_root, previous_tag, WORKSPACE_MANIFEST_PATH),
        git_file_at_revision(repository_root, "HEAD", WORKSPACE_MANIFEST_PATH),
        git_file_at_revision(repository_root, previous_tag, WORKSPACE_LOCKFILE_PATH),
        git_file_at_revision(repository_root, "HEAD", WORKSPACE_LOCKFILE_PATH),
    ) else {
        return false;
    };
    is_lockfile_version_only_diff(
        &base_lockfile,
        &head_lockfile,
        &base_manifest,
        &head_manifest,
    )
}

fn contains_path(paths: &[String], target_path: &str) -> bool {
    for path in paths {
        if path == target_path {
            return true;
        }
    }
    false
}
