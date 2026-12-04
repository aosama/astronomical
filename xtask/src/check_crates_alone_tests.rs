use std::path::Path;

use serde_json::{Value, json};

use crate::check_crates_alone::{
    CrateCheck, DIRECT_MLX_FEATURE, FailedCrateCheck, crate_check_command, crate_checks_to_run,
    first_error_line, last_lines, remaining_seconds_estimate, report_failures,
};

/// A fictional workspace: two crates under `crates/`, one of them with a
/// direct-MLX feature, and three members outside that folder, one of them in
/// a sibling folder whose name only starts with `crates`.
fn fictional_workspace_metadata() -> Value {
    json!({
        "workspace_root": "/workspace",
        "packages": [
            {
                "name": "qwen35",
                "manifest_path": "/workspace/crates/families/text/qwen35/Cargo.toml",
                "features": { "default": [], "direct-mlx": ["engine-core/direct-mlx"] }
            },
            {
                "name": "lowercase-hex",
                "manifest_path": "/workspace/crates/foundation/lowercase-hex/Cargo.toml",
                "features": {}
            },
            {
                "name": "astronomical-daemon",
                "manifest_path": "/workspace/apps/daemon/Cargo.toml",
                "features": { "direct-mlx": [] }
            },
            {
                "name": "retired-copy",
                "manifest_path": "/workspace/crates-old/retired-copy/Cargo.toml",
                "features": {}
            },
            {
                "name": "xtask",
                "manifest_path": "/workspace/xtask/Cargo.toml",
                "features": {}
            }
        ]
    })
}

fn crate_check(package_name: &str, added_feature: Option<&'static str>) -> CrateCheck {
    CrateCheck {
        package_name: package_name.to_owned(),
        added_feature,
    }
}

#[test]
fn should_check_every_crate_under_crates_and_add_direct_mlx_only_where_declared() {
    let crate_checks = crate_checks_to_run(&fictional_workspace_metadata(), &[]).unwrap();

    assert_eq!(
        crate_checks,
        [
            crate_check("qwen35", None),
            crate_check("qwen35", Some(DIRECT_MLX_FEATURE)),
            crate_check("lowercase-hex", None),
        ]
    );
}

#[test]
fn should_leave_out_a_crate_this_host_cannot_build() {
    let crate_checks =
        crate_checks_to_run(&fictional_workspace_metadata(), &["qwen35".to_owned()]).unwrap();

    assert_eq!(crate_checks, [crate_check("lowercase-hex", None)]);
}

#[test]
fn should_refuse_metadata_without_a_workspace_root() {
    let metadata_without_root = json!({ "packages": [] });

    assert!(crate_checks_to_run(&metadata_without_root, &[]).is_err());
}

#[test]
fn should_check_one_crate_alone_with_its_added_feature() {
    let default_command =
        crate_check_command(Path::new("/workspace"), &crate_check("qwen35", None));
    let direct_mlx_command = crate_check_command(
        Path::new("/workspace"),
        &crate_check("qwen35", Some(DIRECT_MLX_FEATURE)),
    );

    let default_arguments: Vec<_> = default_command.get_args().collect();
    let direct_mlx_arguments: Vec<_> = direct_mlx_command.get_args().collect();
    assert_eq!(
        default_arguments,
        [
            "check",
            "--locked",
            "-p",
            "qwen35",
            "--all-targets",
            "--message-format",
            "short"
        ]
    );
    assert_eq!(
        direct_mlx_arguments,
        [
            "check",
            "--locked",
            "-p",
            "qwen35",
            "--all-targets",
            "--message-format",
            "short",
            "--features",
            "direct-mlx"
        ]
    );
}

#[test]
fn should_name_the_first_compiler_error_and_skip_warnings_before_it() {
    let cargo_stderr = "    Checking qwen35 v0.2.145\n\
        crates/families/text/qwen35/src/lib.rs:4:1: warning: unused import\n\
        crates/families/text/qwen35/src/model.rs:12:5: error[E0433]: failed to resolve: use of undeclared crate `mlx_bridge`\n\
        error: could not compile `qwen35` (lib) due to 1 previous error\n";

    assert_eq!(
        first_error_line(cargo_stderr),
        "crates/families/text/qwen35/src/model.rs:12:5: error[E0433]: failed to resolve: use of undeclared crate `mlx_bridge`"
    );
}

#[test]
fn should_fall_back_to_cargo_last_line_when_no_line_is_an_error() {
    let cargo_stderr = "    Updating index\n  the lock file needs to be updated\n\n";

    assert_eq!(
        first_error_line(cargo_stderr),
        "the lock file needs to be updated"
    );
    assert_eq!(first_error_line(""), "");
}

#[test]
fn should_estimate_the_remaining_time_from_the_pace_so_far() {
    assert_eq!(remaining_seconds_estimate(0, 0, 82), 0);
    assert_eq!(remaining_seconds_estimate(30, 10, 40), 90);
    assert_eq!(remaining_seconds_estimate(120, 82, 82), 0);
}

#[test]
fn should_fail_naming_how_many_checks_failed_and_pass_when_none_did() {
    let failed_checks = [FailedCrateCheck {
        crate_check: crate_check("qwen35", None),
        first_error_line: "error: could not compile `qwen35`".to_owned(),
        cargo_output_tail: "error: could not compile `qwen35`".to_owned(),
    }];

    assert!(report_failures(82, &[]).is_ok());
    let failure_message = report_failures(82, &failed_checks).unwrap_err();
    assert!(failure_message.starts_with("1 of 82 crate checks failed"));
}

#[test]
fn should_keep_only_the_last_lines_of_cargo_output() {
    let cargo_stderr = "one\ntwo\nthree\nfour";

    assert_eq!(last_lines(cargo_stderr, 2), "three\nfour");
    assert_eq!(last_lines(cargo_stderr, 10), "one\ntwo\nthree\nfour");
    assert_eq!(last_lines("", 2), "");
}
