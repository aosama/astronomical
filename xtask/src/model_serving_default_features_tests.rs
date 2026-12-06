use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::model_serving_default_features::{
    DEFAULT_WORLD_PACKAGES, QUANTIZATION_PROBE_PACKAGE, package_clippy_command,
    packages_this_host_builds,
};
use crate::staged_package_scope::{WorkspaceMember, workspace_members};
use crate::workspace_root_from_manifest_directory;

const PRE_COMMIT_HOOK_RELATIVE_PATH: &str = ".githooks/pre-commit";
const GUARD_COMMAND_PREFIX: &str = "if git diff --cached --name-only | grep -Eq '";
const GUARD_COMMAND_SUFFIX: &str = "'; then";
const MODEL_SERVING_CHECK_MARKER: &str = "check=model-serving-default-features";

#[test]
fn should_lint_every_default_world_crate_when_nothing_is_left_out() {
    let buildable_packages = packages_this_host_builds(&DEFAULT_WORLD_PACKAGES, &[]);

    assert_eq!(buildable_packages, DEFAULT_WORLD_PACKAGES);
}

#[test]
fn should_drop_only_the_left_out_crates_and_keep_the_order() {
    let packages_left_out = [
        "engine-core".to_owned(),
        "qwen35".to_owned(),
        "model-serving".to_owned(),
    ];

    let buildable_packages = packages_this_host_builds(&DEFAULT_WORLD_PACKAGES, &packages_left_out);

    assert_eq!(
        buildable_packages,
        [
            "model-primitives",
            "speech",
            "artifact-validation",
            "image-generation",
            "decision-models"
        ]
    );
}

#[test]
fn should_leave_nothing_to_lint_when_every_crate_is_left_out() {
    let packages_left_out = [QUANTIZATION_PROBE_PACKAGE.to_owned()];

    assert!(
        packages_this_host_builds(&[QUANTIZATION_PROBE_PACKAGE], &packages_left_out).is_empty()
    );
}

#[test]
fn should_keep_the_macos_default_world_command_exactly_as_the_hook_ran_it() {
    let clippy_command = package_clippy_command(Path::new("/workspace"), &DEFAULT_WORLD_PACKAGES);

    let clippy_arguments: Vec<_> = clippy_command.get_args().collect();
    assert_eq!(
        clippy_arguments,
        [
            "clippy",
            "-p",
            "model-primitives",
            "-p",
            "speech",
            "-p",
            "artifact-validation",
            "-p",
            "image-generation",
            "-p",
            "engine-core",
            "-p",
            "qwen35",
            "-p",
            "decision-models",
            "-p",
            "model-serving",
            "--all-targets",
        ]
    );
}

#[test]
fn should_keep_the_quantization_probe_in_its_own_call() {
    let clippy_command =
        package_clippy_command(Path::new("/workspace"), &[QUANTIZATION_PROBE_PACKAGE]);

    let clippy_arguments: Vec<_> = clippy_command.get_args().collect();
    assert_eq!(
        clippy_arguments,
        ["clippy", "-p", "qwen35-quantization-probe", "--all-targets"]
    );
}

#[test]
fn should_match_every_default_features_crate_in_the_pre_commit_guard() {
    let repository_root = workspace_root_from_manifest_directory();
    let guard_pattern = read_pre_commit_guard_pattern(&repository_root);
    let workspace_packages = workspace_members(&repository_root)
        .expect("workspace members should resolve from cargo metadata");

    let mut linted_packages: Vec<&str> = DEFAULT_WORLD_PACKAGES.to_vec();
    linted_packages.push(QUANTIZATION_PROBE_PACKAGE);
    for linted_package in linted_packages {
        let package_directory = member_directory_for_package(&workspace_packages, linted_package);
        for relative_file in ["src/lib.rs", "Cargo.toml", "src/nested/module.rs"] {
            let staged_path = format!("{package_directory}/{relative_file}");
            assert!(
                grep_extended_matches(&guard_pattern, &staged_path),
                "pre-commit guard `{guard_pattern}` should match `{staged_path}` for crate `{linted_package}`"
            );
        }
    }
}

#[test]
fn should_reject_unrelated_and_legacy_flat_paths_in_the_pre_commit_guard() {
    let repository_root = workspace_root_from_manifest_directory();
    let guard_pattern = read_pre_commit_guard_pattern(&repository_root);

    let unrelated_and_legacy_paths = [
        "README.md",
        "apps/daemon/src/lib.rs",
        "crates/foundation/memory-policy/src/lib.rs",
        "crates/engine/astro-expert-cache/src/lib.rs",
        "crates/families/speech/kokoro/src/lib.rs",
        "crates/families/text/inkling2/src/lib.rs",
        "crates/model-serving/src/lib.rs",
        "crates/qwen35/src/lib.rs",
        "crates/qwen35-quantization-probe/src/lib.rs",
    ];
    for candidate_path in unrelated_and_legacy_paths {
        assert!(
            !grep_extended_matches(&guard_pattern, candidate_path),
            "pre-commit guard `{guard_pattern}` should not match `{candidate_path}`"
        );
    }
}

#[test]
fn should_enforce_anchor_and_directory_boundaries_in_the_pre_commit_guard() {
    let repository_root = workspace_root_from_manifest_directory();
    let guard_pattern = read_pre_commit_guard_pattern(&repository_root);

    let boundary_non_matches = [
        "",
        "crates/engine/model-serving",
        "crates/engine/model-serving-extra/src/lib.rs",
        "crates/families/speech/speech-extra/src/lib.rs",
        "nested/crates/engine/model-serving/src/lib.rs",
    ];
    for candidate_path in boundary_non_matches {
        assert!(
            !grep_extended_matches(&guard_pattern, candidate_path),
            "pre-commit guard `{guard_pattern}` should reject boundary path `{candidate_path}`"
        );
    }
}

#[test]
fn should_extract_guard_pattern_only_for_the_model_serving_check_block() {
    assert_eq!(extract_model_serving_guard_pattern(""), None);

    let closed_prior_block = concat!(
        "if git diff --cached --name-only | grep -Eq '^other/'; then\n",
        "    printf 'check=other'\n",
        "fi\n",
        "printf 'check=model-serving-default-features'\n",
    );
    assert_eq!(
        extract_model_serving_guard_pattern(closed_prior_block),
        None
    );

    let matching_block = concat!(
        "if git diff --cached --name-only | grep -Eq '^crates/engine/model-serving/'; then\n",
        "    printf '[pre-commit] status=start check=model-serving-default-features'\n",
        "fi\n",
    );
    assert_eq!(
        extract_model_serving_guard_pattern(matching_block),
        Some("^crates/engine/model-serving/")
    );
}

fn read_pre_commit_guard_pattern(repository_root: &Path) -> String {
    let hook_path = repository_root.join(PRE_COMMIT_HOOK_RELATIVE_PATH);
    let hook_text =
        std::fs::read_to_string(&hook_path).expect("the pre-commit hook should be readable");
    extract_model_serving_guard_pattern(&hook_text)
        .expect("the pre-commit hook should guard model-serving-default-features with grep -Eq")
        .to_owned()
}

/// Extracts the `grep -Eq` pattern from the `if` block that runs the
/// `model-serving-default-features` check, clearing any prior block on `fi`
/// so an unrelated earlier guard cannot be mistaken for it.
fn extract_model_serving_guard_pattern(hook_text: &str) -> Option<&str> {
    let mut active_guard_pattern: Option<&str> = None;
    for hook_line in hook_text.lines() {
        let trimmed_line = hook_line.trim();
        if trimmed_line == "fi" {
            active_guard_pattern = None;
        } else if let Some(guard_pattern) = parse_guard_pattern_line(trimmed_line) {
            active_guard_pattern = Some(guard_pattern);
        } else if trimmed_line.contains(MODEL_SERVING_CHECK_MARKER) {
            return active_guard_pattern;
        }
    }
    None
}

fn parse_guard_pattern_line(hook_line: &str) -> Option<&str> {
    hook_line
        .strip_prefix(GUARD_COMMAND_PREFIX)?
        .strip_suffix(GUARD_COMMAND_SUFFIX)
}

fn member_directory_for_package<'packages>(
    workspace_packages: &'packages [WorkspaceMember],
    package_name: &str,
) -> &'packages str {
    for workspace_package in workspace_packages {
        if workspace_package.name == package_name {
            return workspace_package.directory.as_str();
        }
    }
    panic!("workspace metadata did not list package `{package_name}`");
}

/// Exercises the host `grep -Eq` binary directly rather than a separate Rust
/// regex engine so POSIX ERE behavior matches `.githooks/pre-commit` itself.
fn grep_extended_matches(guard_pattern: &str, candidate_path: &str) -> bool {
    let mut grep_child = Command::new("grep")
        .args(["-Eq", guard_pattern])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("grep should be available on PATH");
    if let Some(mut grep_stdin) = grep_child.stdin.take() {
        writeln!(grep_stdin, "{candidate_path}").expect("writing candidate path to grep stdin");
    }
    let grep_status = grep_child.wait().expect("grep should exit cleanly");
    match grep_status.code() {
        Some(0) => true,
        Some(1) => false,
        other_code => {
            panic!("grep -Eq failed with status {other_code:?} for pattern `{guard_pattern}`")
        }
    }
}
