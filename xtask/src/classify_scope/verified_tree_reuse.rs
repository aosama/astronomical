//! What a default-branch push may leave out because its exact tree already
//! passed on its pull request.
//!
//! A merge whose tree passed and that has nothing to publish skips every macOS
//! lane. A merge that touches what the `github_actions_cache` entries are keyed
//! on (the workflow, an action, the lockfile, the tool pins, the Swift apps)
//! must still build, because pull requests can only restore what the default
//! branch saved. Until 2026-11-30 such a merge also ran every test again on
//! bytes that had just passed them: 22 of 27 default-branch runs measured
//! that day repeated the unit and integration lanes, about 6 of each run's
//! 15.7 macOS runner-minutes, to publish entries the build alone saves. The
//! build still runs for those merges; the lanes that only run tests do not.

use std::io::Write;
use std::path::Path;

use super::lane_inputs::is_github_actions_cache_input_path;
use super::{
    ChangeScopeVerdict, CiEvent, changed_paths_between, commit_exists,
    native_inputs_changed_between,
};
use crate::verified_tree::{is_tree_already_verified, last_default_branch_run_commit};

/// What the proof that this tree already passed lets a run leave out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedTreeReuse {
    /// Nothing is proven, or the run is not a default-branch push.
    Nothing,
    /// The tests passed on these bytes, but the run has entries to publish:
    /// the build runs and the lanes that only run tests do not.
    TestRuns,
    /// The tests passed and there is nothing to publish: no macOS lane runs.
    MacosLanes,
}

/// The reuse a verified tree allows, from whether the run also has entries
/// of the `github_actions_cache` to publish.
pub fn verified_tree_reuse(
    is_tree_verified: bool,
    has_entries_to_publish: bool,
) -> VerifiedTreeReuse {
    match (is_tree_verified, has_entries_to_publish) {
        (false, _) => VerifiedTreeReuse::Nothing,
        (true, true) => VerifiedTreeReuse::TestRuns,
        (true, false) => VerifiedTreeReuse::MacosLanes,
    }
}

/// The verdict a reuse leaves: a run that only publishes keeps its macOS
/// lanes and says so in its classification.
pub fn verdict_after_reuse(
    verdict: ChangeScopeVerdict,
    tree_reuse: VerifiedTreeReuse,
) -> ChangeScopeVerdict {
    match tree_reuse {
        VerifiedTreeReuse::Nothing => verdict,
        VerifiedTreeReuse::TestRuns => ChangeScopeVerdict {
            classification: "verified_tree_publishing_only".to_owned(),
            ..verdict
        },
        VerifiedTreeReuse::MacosLanes => verdict_for_verified_tree(verdict),
    }
}

/// The git and GitHub edge. Only a default-branch push that needs the macOS
/// lanes asks, because the answer costs network calls.
pub(super) fn verified_tree_reuse_for(
    repository_root: &Path,
    event: CiEvent,
    verdict: &ChangeScopeVerdict,
    changed_paths: &[String],
    head_sha: &str,
) -> VerifiedTreeReuse {
    if event != CiEvent::Push || !verdict.macos_verification_required {
        return VerifiedTreeReuse::Nothing;
    }
    if !is_tree_already_verified(repository_root, head_sha) {
        return VerifiedTreeReuse::Nothing;
    }
    let has_entries_to_publish = !may_reuse_verified_tree(event, verdict, changed_paths)
        || !are_default_branch_github_actions_caches_current(repository_root, head_sha);
    verified_tree_reuse(true, has_entries_to_publish)
}

/// Publishes whether the lanes that only run tests must run. Only a
/// publishing-only run answers false; every other run keeps them.
pub(super) fn publish_verified_tree_reuse(github_output_path: &str, tree_reuse: VerifiedTreeReuse) {
    let rust_test_runs_required = tree_reuse != VerifiedTreeReuse::TestRuns;
    let mut github_output = std::fs::OpenOptions::new()
        .append(true)
        .open(github_output_path)
        .expect("GITHUB_OUTPUT should be appendable");
    writeln!(
        github_output,
        "rust_test_runs_required={rust_test_runs_required}"
    )
    .unwrap();
    eprintln!(
        "[ci-change-scope] verified_tree_reuse={tree_reuse:?} rust_test_runs_required={rust_test_runs_required}"
    );
}

/// Whether a default-branch push has nothing to publish, judged from what it
/// changed: with a verified tree it could then skip the macOS lanes.
pub fn may_reuse_verified_tree(
    event: CiEvent,
    verdict: &ChangeScopeVerdict,
    changed_paths: &[String],
) -> bool {
    if event != CiEvent::Push || !verdict.macos_verification_required {
        return false;
    }
    // The answer says why: without it a run that repeated the macOS lanes
    // logged nothing, and a merge that publishes read the same as one whose
    // base moved.
    if verdict.native_inputs_changed {
        eprintln!("[ci-change-scope] has_entries_to_publish=true reason=native-inputs-changed");
        return false;
    }
    for changed_path in changed_paths {
        if is_github_actions_cache_input_path(changed_path) {
            eprintln!(
                "[ci-change-scope] has_entries_to_publish=true reason=github_actions_cache-input path={changed_path}"
            );
            return false;
        }
    }
    true
}

/// The verdict for a push whose exact tree already passed every macOS lane on its
/// pull request. Those lanes would only repeat that proof on identical bytes.
pub fn verdict_for_verified_tree(verdict: ChangeScopeVerdict) -> ChangeScopeVerdict {
    ChangeScopeVerdict {
        macos_verification_required: false,
        swift_node_required: false,
        classification: "already_verified_tree".to_owned(),
        ..verdict
    }
}

/// Whether the last default-branch run that really ran the macOS lanes published
/// entries of the `github_actions_cache` for this commit's inputs. The range starts at that run rather than the
/// last push, because a push that skipped those lanes published nothing: a version
/// bump changes `Cargo.lock` and skips them, and the merge after it must publish.
fn are_default_branch_github_actions_caches_current(
    repository_root: &Path,
    head_sha: &str,
) -> bool {
    let Some(last_run_commit) = last_default_branch_run_commit() else {
        return false;
    };
    let is_current = commit_exists(repository_root, &last_run_commit)
        && !has_github_actions_cache_input_change(repository_root, &last_run_commit, head_sha);
    eprintln!("[ci-change-scope] default_branch_caches_current={is_current}");
    is_current
}

/// Anything unreadable counts as a change, which only costs a full run.
fn has_github_actions_cache_input_change(
    repository_root: &Path,
    base_sha: &str,
    head_sha: &str,
) -> bool {
    let Some(changed_paths) = changed_paths_between(repository_root, base_sha, head_sha) else {
        return true;
    };
    for changed_path in &changed_paths {
        if is_github_actions_cache_input_path(changed_path) {
            return true;
        }
    }
    native_inputs_changed_between(repository_root, base_sha, head_sha) != Some(false)
}
