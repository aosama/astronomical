//! The checks of the `neural-engine` lane, each run only when the part of the
//! repository it covers changed.
//!
//! Offline Metal kernel compilation moved to local pre-commit and enforced PR
//! checklist certification (#3750); the static `--skip-compile` check still
//! runs on Linux CI in seconds. Each remaining check follows the paths it
//! reads, and a change that reaches every crate (the workspace manifest, the
//! toolchain, the native inputs) runs them all. A lockfile change runs the
//! checks of the crates whose locked dependencies it changed, which
//! `lockfile_closure` decides.

use std::io::Write;

use super::lockfile_closure::lockfile_change_reaches;

const NEURAL_ENGINE_PATH_PREFIXES: &[&str] = &["crates/hardware/neural-engine/"];
const TEST_FIXTURE_PATH_PREFIXES: &[&str] = &["verification/test-harness/"];
const MEMORY_POLICY_PATH_PREFIXES: &[&str] = &["crates/foundation/memory-policy/"];
const LINUX_XTASK_TOOLING_PREFIXES: &[&str] = &[
    "tools/xtask-support/",
    "tools/xtask-ci/",
    "tools/xtask-checks/",
    "tools/xtask-bench/",
];
const MACOS_XTASK_APP_PREFIXES: &[&str] = &["tools/xtask-app/"];
/// `xtask/tests/` files compiled and executed exclusively on the Linux
/// `config-contracts` lane. Editing these never changes the macOS `xtask-app`
/// unit or journey binaries that `neural-engine` runs, while any unknown
/// `xtask/tests/` file or `xtask/src/` edit stays fail-safe and opens
/// `xtask_tests_required`.
const LINUX_ONLY_XTASK_TEST_PREFIXES: &[&str] = &[
    "xtask/tests/workflow_",
    "xtask/tests/workflow_contracts/",
    "xtask/tests/contract_support/",
];
const LINUX_ONLY_XTASK_TEST_PATHS: &[&str] = &[
    "xtask/tests/integration_classify_scope_journeys.rs",
    "xtask/tests/cargo_alias_nested_config_contract.rs",
    "xtask/tests/integration_source_size_journeys.rs",
];
/// The lockfile, whose changes are judged by what they reach.
pub(crate) const CARGO_LOCK_PATH: &str = "Cargo.lock";
/// A change to any of these reaches every crate, so every check runs. The
/// lane's own definition is here too, or a broken step would merge unrun.
const EVERY_CHECK_PATHS: &[&str] = &[
    "Cargo.toml",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
];

/// The crates a lockfile change reaches, of the ones these targeted checks build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LockfileReach {
    pub neural_engine: bool,
    pub xtask: bool,
    pub xtask_linux: bool,
    pub test_fixtures: bool,
    pub memory_policy: bool,
}

impl LockfileReach {
    /// A change that leaves the lockfile as it was.
    pub(crate) const fn nothing() -> Self {
        Self {
            neural_engine: false,
            xtask: false,
            xtask_linux: false,
            test_fixtures: false,
            memory_policy: false,
        }
    }

    /// What the lockfile change between two lockfile texts reaches. A text
    /// that could not be read reaches everything.
    pub(crate) fn between(
        base_lockfile_text: Option<&str>,
        head_lockfile_text: Option<&str>,
    ) -> Self {
        Self {
            neural_engine: lockfile_change_reaches(
                base_lockfile_text,
                head_lockfile_text,
                "neural-engine",
            ),
            xtask: lockfile_change_reaches(base_lockfile_text, head_lockfile_text, "xtask-app")
                || lockfile_change_reaches(base_lockfile_text, head_lockfile_text, "xtask"),
            xtask_linux: lockfile_change_reaches(
                base_lockfile_text,
                head_lockfile_text,
                "xtask-ci",
            ) || lockfile_change_reaches(
                base_lockfile_text,
                head_lockfile_text,
                "xtask-checks",
            ) || lockfile_change_reaches(
                base_lockfile_text,
                head_lockfile_text,
                "xtask-bench",
            ),
            test_fixtures: lockfile_change_reaches(
                base_lockfile_text,
                head_lockfile_text,
                "test-harness",
            ),
            memory_policy: lockfile_change_reaches(
                base_lockfile_text,
                head_lockfile_text,
                "memory-policy",
            ),
        }
    }
}

/// Which targeted checks a run needs. `expert_cache_replay` and
/// `xtask_linux_tests` run on the Linux `config-contracts` lane, so
/// `is_any_required` covers only the three macOS `neural-engine` checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChangedPartChecks {
    pub neural_engine_tests: bool,
    pub xtask_tests: bool,
    pub xtask_linux_tests: bool,
    pub test_fixture_tests: bool,
    pub expert_cache_replay: bool,
}

impl ChangedPartChecks {
    /// Every check: for a run whose changed paths are unknown or that reads
    /// the whole tree (a manual run, an unresolvable history).
    pub(crate) const fn every() -> Self {
        Self {
            neural_engine_tests: true,
            xtask_tests: true,
            xtask_linux_tests: true,
            test_fixture_tests: true,
            expert_cache_replay: true,
        }
    }

    pub(crate) const fn none() -> Self {
        Self {
            neural_engine_tests: false,
            xtask_tests: false,
            xtask_linux_tests: false,
            test_fixture_tests: false,
            expert_cache_replay: false,
        }
    }

    pub(crate) const fn is_any_required(self) -> bool {
        self.neural_engine_tests || self.xtask_tests || self.test_fixture_tests
    }
}

/// The checks `changed_paths` call for. `macos_verification_required` false
/// (a static-only change, a version bump, a tree already verified) needs
/// none: those runs skip every macOS lane.
pub(crate) fn changed_part_checks(
    changed_paths: &[String],
    native_inputs_changed: bool,
    macos_verification_required: bool,
    lockfile_reach: LockfileReach,
) -> ChangedPartChecks {
    if !macos_verification_required {
        return ChangedPartChecks::none();
    }
    if native_inputs_changed || any_path_is_one_of(changed_paths, EVERY_CHECK_PATHS) {
        return ChangedPartChecks::every();
    }
    ChangedPartChecks {
        neural_engine_tests: lockfile_reach.neural_engine
            || any_path_starts_with(changed_paths, NEURAL_ENGINE_PATH_PREFIXES),
        xtask_tests: lockfile_reach.xtask || any_macos_xtask_test_input(changed_paths),
        xtask_linux_tests: lockfile_reach.xtask_linux
            || any_path_starts_with(changed_paths, LINUX_XTASK_TOOLING_PREFIXES),
        test_fixture_tests: lockfile_reach.test_fixtures
            || any_path_starts_with(changed_paths, TEST_FIXTURE_PATH_PREFIXES),
        expert_cache_replay: lockfile_reach.memory_policy
            || any_path_starts_with(changed_paths, MEMORY_POLICY_PATH_PREFIXES),
    }
}

fn any_macos_xtask_test_input(changed_paths: &[String]) -> bool {
    changed_paths
        .iter()
        .any(|changed_path| is_macos_xtask_test_input(changed_path))
}

fn is_macos_xtask_test_input(changed_path: &str) -> bool {
    if any_path_starts_with(&[changed_path.to_owned()], MACOS_XTASK_APP_PREFIXES) {
        return true;
    }
    if !changed_path.starts_with("xtask/") {
        return false;
    }
    if LINUX_ONLY_XTASK_TEST_PATHS.contains(&changed_path) {
        return false;
    }
    !LINUX_ONLY_XTASK_TEST_PREFIXES
        .iter()
        .any(|prefix| changed_path.starts_with(prefix))
}

fn any_path_starts_with(changed_paths: &[String], path_prefixes: &[&str]) -> bool {
    for changed_path in changed_paths {
        for path_prefix in path_prefixes {
            if changed_path.starts_with(path_prefix) {
                return true;
            }
        }
    }
    false
}

fn any_path_is_one_of(changed_paths: &[String], whole_paths: &[&str]) -> bool {
    for changed_path in changed_paths {
        if whole_paths.contains(&changed_path.as_str()) {
            return true;
        }
    }
    false
}

/// The lines the classifier appends to `GITHUB_OUTPUT`, one a check and one
/// saying whether the lane has anything to run.
pub(crate) fn output_lines(part_checks: ChangedPartChecks) -> Vec<String> {
    vec![
        format!(
            "neural_engine_tests_required={}",
            part_checks.neural_engine_tests
        ),
        format!("xtask_tests_required={}", part_checks.xtask_tests),
        format!(
            "xtask_linux_tests_required={}",
            part_checks.xtask_linux_tests
        ),
        format!(
            "test_fixture_tests_required={}",
            part_checks.test_fixture_tests
        ),
        format!(
            "changed_part_checks_required={}",
            part_checks.is_any_required()
        ),
        format!(
            "expert_cache_replay_required={}",
            part_checks.expert_cache_replay
        ),
    ]
}

pub(crate) fn publish_changed_part_checks(
    github_output_path: &str,
    part_checks: ChangedPartChecks,
) {
    let mut github_output = std::fs::OpenOptions::new()
        .append(true)
        .open(github_output_path)
        .expect("GITHUB_OUTPUT should be appendable");
    let published_lines = output_lines(part_checks);
    for published_line in &published_lines {
        writeln!(github_output, "{published_line}").expect("GITHUB_OUTPUT should be writable");
    }
    eprintln!("[ci-change-scope] {}", published_lines.join(" "));
}
