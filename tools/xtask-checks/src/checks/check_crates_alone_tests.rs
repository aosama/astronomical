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
                "name": "qwen35-dense",
                "manifest_path": "/workspace/crates/families/text/qwen35-dense/Cargo.toml",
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

fn crate_check(package_name: &str, added_feature: Option<&str>) -> CrateCheck {
    CrateCheck {
        package_name: package_name.to_owned(),
        uses_default_features: true,
        features: added_feature.map(str::to_owned),
    }
}

fn isolated_family_check(features: &str) -> CrateCheck {
    CrateCheck {
        package_name: "model-serving".to_owned(),
        uses_default_features: false,
        features: Some(features.to_owned()),
    }
}

#[test]
fn should_check_every_crate_under_crates_and_add_direct_mlx_only_where_declared() {
    let crate_checks = crate_checks_to_run(&fictional_workspace_metadata(), &[]).unwrap();

    assert_eq!(
        crate_checks,
        [
            crate_check("qwen35-dense", None),
            crate_check("qwen35-dense", Some(DIRECT_MLX_FEATURE)),
            crate_check("lowercase-hex", None),
        ]
    );
}

#[test]
fn should_add_isolated_model_serving_checks_for_every_family_feature() {
    let metadata_with_serving = json!({
        "workspace_root": "/workspace",
        "packages": [
            {
                "name": "model-serving",
                "manifest_path": "/workspace/crates/serving/model-serving/Cargo.toml",
                "features": {
                    "default": ["family-qwen35-dense", "family-prism-ternary"],
                    "direct-mlx": ["prism-ternary?/direct-mlx", "qwen35-dense?/direct-mlx"],
                    "gradient-check": ["direct-mlx"],
                    "family-qwen35-dense": ["dep:qwen35-dense"],
                    "family-prism-ternary": ["dep:prism-ternary"]
                }
            }
        ]
    });

    let crate_checks = crate_checks_to_run(&metadata_with_serving, &[]).unwrap();

    assert_eq!(
        crate_checks,
        [
            crate_check("model-serving", None),
            crate_check("model-serving", Some(DIRECT_MLX_FEATURE)),
            isolated_family_check("family-prism-ternary"),
            isolated_family_check("direct-mlx,family-prism-ternary"),
            isolated_family_check("family-qwen35-dense"),
            isolated_family_check("direct-mlx,family-qwen35-dense"),
        ]
    );
    assert_eq!(
        isolated_family_check("direct-mlx,family-qwen35-dense").feature_set_label(),
        "no-default:direct-mlx,family-qwen35-dense"
    );
}

#[test]
fn should_skip_model_serving_family_checks_when_serving_is_left_out_or_lacks_direct_mlx() {
    let metadata_without_direct_mlx = json!({
        "workspace_root": "/workspace",
        "packages": [
            {
                "name": "model-serving",
                "manifest_path": "/workspace/crates/serving/model-serving/Cargo.toml",
                "features": {
                    "family-qwen35-dense": ["dep:qwen35-dense"]
                }
            }
        ]
    });

    assert_eq!(
        crate_checks_to_run(&metadata_without_direct_mlx, &[]).unwrap(),
        [
            crate_check("model-serving", None),
            isolated_family_check("family-qwen35-dense"),
        ]
    );
    assert!(
        crate_checks_to_run(&metadata_without_direct_mlx, &["model-serving".to_owned()])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn should_leave_out_a_crate_this_host_cannot_build() {
    let crate_checks = crate_checks_to_run(
        &fictional_workspace_metadata(),
        &["qwen35-dense".to_owned()],
    )
    .unwrap();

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
        crate_check_command(Path::new("/workspace"), &crate_check("qwen35-dense", None));
    let direct_mlx_command = crate_check_command(
        Path::new("/workspace"),
        &crate_check("qwen35-dense", Some(DIRECT_MLX_FEATURE)),
    );
    let isolated_family_command = crate_check_command(
        Path::new("/workspace"),
        &isolated_family_check("direct-mlx,family-qwen35-dense"),
    );

    let default_arguments: Vec<_> = default_command.get_args().collect();
    let direct_mlx_arguments: Vec<_> = direct_mlx_command.get_args().collect();
    let isolated_family_arguments: Vec<_> = isolated_family_command.get_args().collect();
    assert_eq!(
        default_arguments,
        [
            "check",
            "--locked",
            "-p",
            "qwen35-dense",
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
            "qwen35-dense",
            "--all-targets",
            "--message-format",
            "short",
            "--features",
            "direct-mlx"
        ]
    );
    assert_eq!(
        isolated_family_arguments,
        [
            "check",
            "--locked",
            "-p",
            "model-serving",
            "--all-targets",
            "--message-format",
            "short",
            "--no-default-features",
            "--features",
            "direct-mlx,family-qwen35-dense"
        ]
    );
}

#[test]
fn should_name_the_first_compiler_error_and_skip_warnings_before_it() {
    let cargo_stderr = "    Checking qwen35-dense v0.2.145\n\
        crates/families/text/qwen35-dense/src/lib.rs:4:1: warning: unused import\n\
        crates/families/text/qwen35-dense/src/model.rs:12:5: error[E0433]: failed to resolve: use of undeclared crate `mlx_bridge`\n\
        error: could not compile `qwen35-dense` (lib) due to 1 previous error\n";

    assert_eq!(
        first_error_line(cargo_stderr),
        "crates/families/text/qwen35-dense/src/model.rs:12:5: error[E0433]: failed to resolve: use of undeclared crate `mlx_bridge`"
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
        crate_check: crate_check("qwen35-dense", None),
        first_error_line: "error: could not compile `qwen35-dense`".to_owned(),
        cargo_output_tail: "error: could not compile `qwen35-dense`".to_owned(),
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
