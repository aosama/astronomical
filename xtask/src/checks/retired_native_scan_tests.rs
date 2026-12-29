//! Unit tests for the pure logic of `cargo xtask scan-retired-native-output`,
//! the Phase 0 probe tracking issue #1486.

use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::retired_native_scan::{
    ScanArguments, allocated_bytes_under, gate_error_message, is_retired_candidate_directory,
    parse_scan_arguments, scan_root_for_retired_candidates, scan_root_is_refused,
};

fn owned(arguments: &[&str]) -> Vec<String> {
    arguments
        .iter()
        .map(|argument| (*argument).to_owned())
        .collect()
}

/// A build-script generation of the runtime-integration package as Cargo
/// names it now.
fn generation_out_directory(root: &Path, generation_suffix: &str) -> PathBuf {
    root.join("debug")
        .join("build")
        .join(format!("runtime-integration-{generation_suffix}"))
        .join("out")
}

/// The same generation under the package's pre-rename name, as it lingers
/// in targets built before the crate names lost their prefix.
fn pre_rename_generation_out_directory(root: &Path, generation_suffix: &str) -> PathBuf {
    root.join("debug")
        .join("build")
        .join(format!(
            "astronomical-runtime-integration-{generation_suffix}"
        ))
        .join("out")
}

struct ScanFixture {
    root_directory: PathBuf,
    legacy_directory: PathBuf,
    removal_directory: PathBuf,
}

impl Drop for ScanFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root_directory);
    }
}

/// Two genuine retired candidates (one under each generation spelling), a
/// misplaced decoy at the wrong depth, a symlink decoy inside an `out`
/// directory, and ordinary Cargo incremental noise.
fn install_scan_fixture(fixture_label: &str) -> ScanFixture {
    let root_directory = std::env::temp_dir().join(format!(
        "retired-scan-walk-{fixture_label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root_directory);
    let out_directory = generation_out_directory(&root_directory, "gen1");
    let legacy_directory = out_directory.join("mlx-c-runtime-build");
    fs::create_dir_all(legacy_directory.join("CMakeFiles"))
        .expect("the legacy fixture should be creatable");
    fs::write(legacy_directory.join("build.ninja"), "fixture\n")
        .expect("the legacy fixture file should be writable");
    let removal_directory = pre_rename_generation_out_directory(&root_directory, "gen0")
        .join(".mlx-c-runtime-build.astronomical-removing-9-0");
    fs::create_dir_all(&removal_directory).expect("the removal fixture should be creatable");
    fs::create_dir_all(root_directory.join("debug/mlx-c-runtime-build"))
        .expect("the decoy should be creatable");
    let symlink_decoy_target = root_directory.join("elsewhere");
    fs::create_dir_all(&symlink_decoy_target).expect("the symlink target should be creatable");
    let _ = std::os::unix::fs::symlink(
        &symlink_decoy_target,
        out_directory.join("mlx-c-runtime-build-link"),
    );
    fs::create_dir_all(root_directory.join("debug/incremental"))
        .expect("the ordinary noise should be creatable");
    ScanFixture {
        root_directory,
        legacy_directory,
        removal_directory,
    }
}

#[test]
fn should_parse_scan_arguments_help_flags_and_reject_invalid_invocations() {
    assert_eq!(
        parse_scan_arguments(&owned(&[])),
        ScanArguments::Scan {
            target_directory_override: None,
            extra_scan_roots: Vec::new(),
            fail_on_found: false,
        }
    );
    assert_eq!(
        parse_scan_arguments(&owned(&[
            "--target-directory",
            "/tmp/target",
            "--fail-on-found",
            "/tmp/scan-root-a",
            "/tmp/scan-root-b",
        ])),
        ScanArguments::Scan {
            target_directory_override: Some("/tmp/target".to_owned()),
            extra_scan_roots: vec!["/tmp/scan-root-a".to_owned(), "/tmp/scan-root-b".to_owned(),],
            fail_on_found: true,
        }
    );
    for help_flag in ["--help", "-h"] {
        assert_eq!(
            parse_scan_arguments(&owned(&[help_flag])),
            ScanArguments::PrintHelp
        );
    }
    for invalid_invocation in [
        &["--target-directory"][..],
        &["--target-directory", "--fail-on-found"],
        &[
            "--target-directory",
            "/tmp/a",
            "--target-directory",
            "/tmp/b",
        ],
        &["--fail-on-found", "--fail-on-found"],
        &["--apply"],
    ] {
        assert_eq!(
            parse_scan_arguments(&owned(invalid_invocation)),
            ScanArguments::PrintUsage
        );
    }
}

#[test]
fn should_classify_retired_candidate_directories_across_current_and_legacy_package_names() {
    for valid_out_directory in [
        PathBuf::from("/fixture/debug/build/astronomical-runtime-integration-abc123/out"),
        PathBuf::from("/fixture/debug/build/runtime-integration-abc123/out"),
    ] {
        assert!(is_retired_candidate_directory(
            &valid_out_directory,
            "mlx-c-runtime-build".as_ref()
        ));
        assert!(is_retired_candidate_directory(
            &valid_out_directory,
            ".mlx-c-runtime-build.astronomical-removing-4711-0".as_ref()
        ));
        for unrelated_directory_name in ["mlx-c-runtime", "something-else"] {
            assert!(!is_retired_candidate_directory(
                &valid_out_directory,
                unrelated_directory_name.as_ref()
            ));
        }
    }

    for rejected_parent in [
        PathBuf::from("/fixture/debug/build/model-primitives-abc123/out"),
        PathBuf::from("/fixture/debug/build/other-crate-abc/out"),
        PathBuf::from("/fixture/debug/mlx-c-runtime-build"),
        PathBuf::from("/fixture/debug/not-build/astronomical-runtime-integration-abc/out"),
    ] {
        assert!(!is_retired_candidate_directory(
            &rejected_parent,
            "mlx-c-runtime-build".as_ref()
        ));
    }
}

#[test]
fn should_refuse_dangerous_scan_roots_and_format_the_gate_error_message() {
    for refused_root in ["/", ".", ".."] {
        assert!(scan_root_is_refused(refused_root));
    }
    for accepted_root in ["/private/tmp/target", "./target"] {
        assert!(!scan_root_is_refused(accepted_root));
    }

    let gate_error_text = gate_error_message(3);
    assert!(gate_error_text.starts_with("Error: 3 retired native-output directories remain"));
    assert!(gate_error_text.contains("`cargo clean`"));
    assert!(gate_error_text.contains("#1486"));
    // Both the shell cleaner and build-script auto-clear were retired in #1486 Phase 2.
    assert!(!gate_error_text.contains("scripts/"));
    assert!(!gate_error_text.contains("automatically"));
}

#[test]
fn should_walk_targets_collect_sorted_structural_candidates_and_skip_decoys() {
    let fixture = install_scan_fixture("walk");
    let mut far_future_progress_at = Instant::now() + Duration::from_secs(60);
    let scan_summary = scan_root_for_retired_candidates(
        &fixture.root_directory,
        Instant::now(),
        &mut far_future_progress_at,
    );

    assert_eq!(
        scan_summary.retired_directories,
        vec![
            fixture.removal_directory.clone(),
            fixture.legacy_directory.clone(),
        ]
    );
    assert!(scan_summary.directories_walked >= 6);
    assert_eq!(scan_summary.unreadable_directories, 0);
    assert!(scan_summary.retired_allocated_bytes > 0);
}

#[test]
fn should_measure_allocated_bytes_across_nested_subtrees_and_added_files() {
    let scratch_root = tempfile::tempdir().expect("a temporary directory should be available");
    let subtree_directory =
        generation_out_directory(scratch_root.path(), "bytes1").join("mlx-c-runtime-build");
    fs::create_dir_all(subtree_directory.join("CMakeFiles"))
        .expect("the fixture directory should be creatable");
    fs::write(subtree_directory.join("build.ninja"), "fixture contents\n")
        .expect("the fixture file should be writable");
    fs::write(
        subtree_directory.join("CMakeFiles/generated.data"),
        "fixture contents\n",
    )
    .expect("the nested fixture file should be writable");

    let expected_file_bytes: u64 = ["build.ninja", "CMakeFiles/generated.data"]
        .into_iter()
        .map(|fixture_relative_path| {
            fs::symlink_metadata(subtree_directory.join(fixture_relative_path))
                .expect("the fixture file metadata")
                .blocks()
                * 512
        })
        .sum();
    assert!(allocated_bytes_under(&subtree_directory) >= expected_file_bytes);

    // APFS reports 0 blocks for an empty directory while other filesystems count the directory;
    // adding a file must raise the block count on every filesystem.
    let leaf_directory =
        generation_out_directory(scratch_root.path(), "bytes2").join("mlx-c-runtime-build");
    fs::create_dir_all(&leaf_directory).expect("the leaf directory should be creatable");
    let empty_directory_bytes = allocated_bytes_under(&leaf_directory);
    fs::write(leaf_directory.join("artifact.data"), "fixture contents\n")
        .expect("the leaf file should be writable");
    assert!(allocated_bytes_under(&leaf_directory) > empty_directory_bytes);
}
