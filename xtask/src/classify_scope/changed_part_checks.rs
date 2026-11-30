//! The checks of the `neural-engine` lane, each run only when the part of the
//! repository it covers changed.
//!
//! The lane ran all of them on every run that needed macOS: the Neural Engine
//! crate's unit tests, xtask's own tests, the shared test-fixture tests and
//! an offline compile of every Metal kernel, about three minutes of a macOS
//! runner. None of them reads the code an ordinary pull request changes, and
//! the macOS build still compiles every one of those crates. Each check now
//! follows the paths it reads, and a change that reaches every crate (the
//! lockfile, the toolchain, the native inputs) runs them all.

use std::io::Write;

const NEURAL_ENGINE_PATH_PREFIXES: &[&str] = &["crates/hardware/neural-engine/"];
/// xtask's sources, and the release speed data its tests read: the ledgers
/// and the reference set are outside its folder but checked by its tests
/// alone, so a new ledger runs those and nothing else.
const XTASK_PATH_PREFIXES: &[&str] = &["xtask/", "registry/release_speed/"];
const TEST_FIXTURE_PATH_PREFIXES: &[&str] = &["crates/foundation/test-harness/"];
/// The kernel checker reads every Metal file and shared header, the crate
/// that generates their declarations, the pinned and patched MLX sources
/// under `third-party/`, and its own code in xtask.
const METAL_KERNEL_PATH_PREFIXES: &[&str] = &[
    "crates/foundation/metal-kernel-declarations/",
    "third-party/",
    "xtask/src/check_metal_kernels",
];
const METAL_KERNEL_FOLDER_MARKERS: &[&str] = &["/metal/", "/metal_common/"];
/// A change to any of these reaches every crate, so every check runs. The
/// lane's own definition is here too, or a broken step would merge unrun.
const EVERY_CHECK_PATHS: &[&str] = &[
    "Cargo.lock",
    "Cargo.toml",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
];

/// Which of the lane's checks a run needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChangedPartChecks {
    pub neural_engine_tests: bool,
    pub xtask_tests: bool,
    pub test_fixture_tests: bool,
    pub metal_kernel_check: bool,
}

impl ChangedPartChecks {
    /// Every check: for a run whose changed paths are unknown or that reads
    /// the whole tree (a manual run, an unresolvable history).
    pub(crate) const fn every() -> Self {
        Self {
            neural_engine_tests: true,
            xtask_tests: true,
            test_fixture_tests: true,
            metal_kernel_check: true,
        }
    }

    pub(crate) const fn none() -> Self {
        Self {
            neural_engine_tests: false,
            xtask_tests: false,
            test_fixture_tests: false,
            metal_kernel_check: false,
        }
    }

    pub(crate) const fn is_any_required(self) -> bool {
        self.neural_engine_tests
            || self.xtask_tests
            || self.test_fixture_tests
            || self.metal_kernel_check
    }
}

/// The checks `changed_paths` call for. `macos_verification_required` false
/// (a static-only change, a version bump, a tree already verified) needs
/// none: those runs skip every macOS lane.
pub(crate) fn changed_part_checks(
    changed_paths: &[String],
    native_inputs_changed: bool,
    macos_verification_required: bool,
) -> ChangedPartChecks {
    if !macos_verification_required {
        return ChangedPartChecks::none();
    }
    if native_inputs_changed || any_path_is_one_of(changed_paths, EVERY_CHECK_PATHS) {
        return ChangedPartChecks::every();
    }
    ChangedPartChecks {
        neural_engine_tests: any_path_starts_with(changed_paths, NEURAL_ENGINE_PATH_PREFIXES),
        xtask_tests: any_path_starts_with(changed_paths, XTASK_PATH_PREFIXES),
        test_fixture_tests: any_path_starts_with(changed_paths, TEST_FIXTURE_PATH_PREFIXES),
        metal_kernel_check: any_metal_kernel_input(changed_paths),
    }
}

fn any_metal_kernel_input(changed_paths: &[String]) -> bool {
    if any_path_starts_with(changed_paths, METAL_KERNEL_PATH_PREFIXES) {
        return true;
    }
    for changed_path in changed_paths {
        if changed_path.ends_with(".metal") {
            return true;
        }
        for folder_marker in METAL_KERNEL_FOLDER_MARKERS {
            if changed_path.contains(folder_marker) {
                return true;
            }
        }
    }
    false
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
            "test_fixture_tests_required={}",
            part_checks.test_fixture_tests
        ),
        format!(
            "metal_kernel_check_required={}",
            part_checks.metal_kernel_check
        ),
        format!(
            "changed_part_checks_required={}",
            part_checks.is_any_required()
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
