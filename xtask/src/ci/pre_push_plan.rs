//! `cargo xtask pre-push-plan` — decides which expensive checks `.githooks/pre-push`
//! must run for the refs being pushed on standard input.
//!
//! Commit identity verification always runs unconditionally in the hook before
//! this command. Code-shape ratchets (CRAP complexity, duplication) and full
//! workspace `cargo verify` are skipped only when git proves either:
//! - zero commits are ahead of `origin/main` (e.g. a release tag pointing at
//!   `origin/main` or a branch deletion), or
//! - every file changed ahead of `origin/main` is static-only content or a
//!   release-speed ledger (`registry/release_speed/`).
//!
//! When commits change non-static files without touching any code-shape ratchet
//! input (`.rs`, `.swift`, `.ts`, `.tsx`, or the CRAP / duplication baseline
//! files — for example a version bump or catalog JSON update), code-shape
//! ratchets are skipped while `cargo verify` still runs. Any ambiguity fails
//! closed to running every check.

use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;
use std::process::Command;

use crate::classify_scope::is_static_only_path;
use crate::commit_identity::is_absent_object_id;
use crate::model_loading_changed::non_empty_trimmed_lines;

const ORIGIN_MAIN_REF: &str = "origin/main";
const RELEASE_SPEED_DIRECTORY: &str = "registry/release_speed/";

/// Which expensive pre-push checks must run for the current push.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PrePushPlan {
    pub(crate) run_code_shape: bool,
    pub(crate) run_cargo_verify: bool,
    pub(crate) skip_reason: &'static str,
}

impl PrePushPlan {
    pub(crate) const fn run_all() -> Self {
        Self {
            run_code_shape: true,
            run_cargo_verify: true,
            skip_reason: "none",
        }
    }

    pub(crate) const fn skip_all(skip_reason: &'static str) -> Self {
        Self {
            run_code_shape: false,
            run_cargo_verify: false,
            skip_reason,
        }
    }

    pub(crate) const fn cargo_verify_only(skip_reason: &'static str) -> Self {
        Self {
            run_code_shape: false,
            run_cargo_verify: true,
            skip_reason,
        }
    }
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    if !arguments.is_empty() {
        return Err(
            "usage: cargo xtask pre-push-plan (reads git pre-push lines on stdin)".to_owned(),
        );
    }
    let mut stdin_text = String::new();
    std::io::stdin()
        .read_to_string(&mut stdin_text)
        .map_err(|error| {
            format!("[pre-push-plan] status=failed reason=stdin-read error={error}")
        })?;
    let plan = plan_for_repository_push(repository_root, &stdin_text);
    println!("RUN_CODE_SHAPE={}", plan.run_code_shape);
    println!("RUN_CARGO_VERIFY={}", plan.run_cargo_verify);
    println!("SKIP_REASON={}", plan.skip_reason);
    Ok(())
}

/// Extracts non-deletion local object IDs from git's pre-push stdin lines.
/// Returns `None` if any non-empty line is malformed so callers fail closed.
pub(crate) fn pushed_local_object_ids(pre_push_stdin: &str) -> Option<Vec<String>> {
    let mut local_object_ids = Vec::new();
    for pre_push_line in pre_push_stdin.lines() {
        let trimmed_line = pre_push_line.trim();
        if trimmed_line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = trimmed_line.split_whitespace().collect();
        let [_, local_object_id, _, _] = fields.as_slice() else {
            return None;
        };
        if !is_absent_object_id(local_object_id) {
            local_object_ids.push((*local_object_id).to_owned());
        }
    }
    Some(local_object_ids)
}

/// Pure decision over the file paths changed ahead of `origin/main`.
pub(crate) fn plan_for_changed_paths(changed_paths: &[String]) -> PrePushPlan {
    if changed_paths.is_empty() {
        // An empty diff with commits ahead (e.g. an empty commit or unexpected
        // git output) fails closed rather than guessing.
        return PrePushPlan::run_all();
    }
    let mut all_static_or_ledger = true;
    let mut touches_code_shape_input = false;
    for changed_path in changed_paths {
        if !is_pre_push_static_path(changed_path) {
            all_static_or_ledger = false;
        }
        if is_code_shape_input_path(changed_path) {
            touches_code_shape_input = true;
        }
    }
    if all_static_or_ledger {
        return PrePushPlan::skip_all("static-only-changes");
    }
    if !touches_code_shape_input {
        return PrePushPlan::cargo_verify_only("no-code-shape-source-changes");
    }
    PrePushPlan::run_all()
}

fn is_code_shape_input_path(changed_path: &str) -> bool {
    changed_path.ends_with(".rs")
        || changed_path.ends_with(".swift")
        || changed_path.ends_with(".ts")
        || changed_path.ends_with(".tsx")
        || matches!(
            changed_path,
            "duplication-baseline.json"
                | "crap-baseline.json"
                | "crap-admissions.json"
                | ".cargo-crap.toml"
        )
}

fn is_pre_push_static_path(changed_path: &str) -> bool {
    is_static_only_path(changed_path) || changed_path.starts_with(RELEASE_SPEED_DIRECTORY)
}

/// Changed paths ahead of `origin/main` resolved from git's `pre-push` stdin.
pub(crate) enum PrePushPathsOutcome {
    /// `origin/main` is absent, stdin is malformed, or git failed; callers fail closed.
    Unknown,
    /// Zero commits are being pushed ahead of `origin/main` (tag on main or branch delete).
    NoCommitsAhead,
    /// Unique repository-relative paths changed across pushed commits ahead of `origin/main`.
    Ahead(Vec<String>),
}

pub(crate) fn pre_push_paths_ahead_of_origin_main(
    repository_root: &Path,
    pre_push_stdin: &str,
) -> PrePushPathsOutcome {
    if !git_ref_exists(repository_root, ORIGIN_MAIN_REF) {
        return PrePushPathsOutcome::Unknown;
    }
    let Some(local_object_ids) = pushed_local_object_ids(pre_push_stdin) else {
        return PrePushPathsOutcome::Unknown;
    };
    if local_object_ids.is_empty() {
        return PrePushPathsOutcome::NoCommitsAhead;
    }
    let Some(changed_paths) = collect_changed_paths_ahead(repository_root, &local_object_ids)
    else {
        return PrePushPathsOutcome::Unknown;
    };
    if changed_paths.commits_ahead == 0 {
        return PrePushPathsOutcome::NoCommitsAhead;
    }
    PrePushPathsOutcome::Ahead(changed_paths.paths)
}

fn plan_for_repository_push(repository_root: &Path, pre_push_stdin: &str) -> PrePushPlan {
    match pre_push_paths_ahead_of_origin_main(repository_root, pre_push_stdin) {
        PrePushPathsOutcome::Unknown => PrePushPlan::run_all(),
        PrePushPathsOutcome::NoCommitsAhead => {
            PrePushPlan::skip_all("no-commits-ahead-of-origin-main")
        }
        PrePushPathsOutcome::Ahead(changed_paths) => plan_for_changed_paths(&changed_paths),
    }
}

struct ChangedPathsAhead {
    commits_ahead: usize,
    paths: Vec<String>,
}

fn collect_changed_paths_ahead(
    repository_root: &Path,
    local_object_ids: &[String],
) -> Option<ChangedPathsAhead> {
    let mut commits_ahead: usize = 0;
    let mut unique_paths = BTreeSet::new();
    for local_object_id in local_object_ids {
        let count = commits_ahead_of_origin_main(repository_root, local_object_id)?;
        commits_ahead = commits_ahead.saturating_add(count);
        if count == 0 {
            continue;
        }
        for changed_path in diff_paths_against_origin_main(repository_root, local_object_id)? {
            unique_paths.insert(changed_path);
        }
    }
    Some(ChangedPathsAhead {
        commits_ahead,
        paths: unique_paths.into_iter().collect(),
    })
}

fn git_ref_exists(repository_root: &Path, ref_name: &str) -> bool {
    match Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args(["rev-parse", "--verify", "--quiet", ref_name])
        .output()
    {
        Ok(output) => output.status.success(),
        Err(_) => false,
    }
}

fn commits_ahead_of_origin_main(repository_root: &Path, local_object_id: &str) -> Option<usize> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args([
            "rev-list",
            "--count",
            &format!("{ORIGIN_MAIN_REF}..{local_object_id}"),
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout).trim().parse().ok()
}

fn diff_paths_against_origin_main(
    repository_root: &Path,
    local_object_id: &str,
) -> Option<Vec<String>> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repository_root)
        .args([
            "diff",
            "--name-only",
            &format!("{ORIGIN_MAIN_REF}...{local_object_id}"),
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(non_empty_trimmed_lines(&output.stdout))
}
